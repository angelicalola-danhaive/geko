"""
Morphology models for geko.

Adding a new model: subclass MorphologyModel, define _DEFAULT_PARAMETERS,
sample(), and generate_flux_map(), then add to MORPH_REGISTRY.
"""

__all__ = ['MorphologyModel', 'SersicMorphology', 'PixelMorphology', 'MORPH_REGISTRY']

from abc import abstractmethod
import numpy as np
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist

from .param_spec import BaseModel, ParameterSpec
from . import utils


class MorphologyModel(BaseModel):
    """Abstract base for a morphological model.

    sample() returns a dict of morph_params.
    generate_flux_map() returns the oversampled 2D flux array.

    derived_names lists morphology summaries a model records as numpyro
    deterministic sites (not sampled, no prior) instead of sampling them; they are
    summarised in post-processing like sampled parameters.
    """

    derived_names: list = []

    def record_derived(self, morph_params: dict, shared_params: dict,
                       image_shape: int, factor: int):
        """Record derived morphology summaries once the shared kinematics are sampled.
        No-op by default."""
        return None

    @abstractmethod
    def sample(self) -> dict:
        ...

    @abstractmethod
    def generate_flux_map(self, morph_params: dict, shared_params: dict,
                          image_shape: int, factor: int) -> jnp.ndarray:
        ...

    @abstractmethod
    def adjust_for_observation(self, morph_params: dict, theta_rot_deg: float,
                               center: float) -> dict:
        """Return a copy of morph_params adjusted for a specific observation orientation.

        Called once per observation in the multi-obs inference loop so that
        spatially-dependent parameters (position angle, centroids) are rotated
        into the frame of each grism observation.

        Parameters
        ----------
        morph_params : dict
            Parameters as sampled in the reference frame.
        theta_rot_deg : float
            Rotation angle of this observation relative to the reference frame (degrees).
        center : float
            Image centre coordinate (pixels), used as rotation pivot.
        """
        ...

    def set_priors_from_pysersic(self, catalog_row: dict):
        """Apply morphological priors from a pysersic-style catalog dict.

        Keys should follow the pattern {param_name}_{mu|std|min|max},
        e.g. 'r_eff_mu', 'r_eff_std', 'n_mu', 'PA_morph_mu', etc.
        Keys that have no effect are printed (see param_spec._apply_overrides_to_specs).
        """
        self.apply_prior_overrides(catalog_row)


class SersicMorphology(MorphologyModel):
    """Parametric Sersic morphology model.

    Rendered as a pixel-integrated mixture of Gaussians (utils.sersic_image), which
    is accurate for n >= utils.SERSIC_N_MIN (0.65, as in PySersic); the n prior is
    never allowed below that.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._enforce_n_min()

    def apply_prior_overrides(self, overrides: dict, report_unknown: bool = True):
        matched = super().apply_prior_overrides(overrides, report_unknown)
        self._enforce_n_min()
        return matched

    def _enforce_n_min(self):
        for spec in self.parameters:
            if spec.name == 'n' and (spec.prior_min is None or spec.prior_min < utils.SERSIC_N_MIN):
                if spec.prior_min is not None:
                    import warnings
                    warnings.warn(f"Sersic n prior minimum {spec.prior_min} is below {utils.SERSIC_N_MIN}, "
                                  f"where the Gaussian-mixture renderer is accurate; raising it to {utils.SERSIC_N_MIN}.")
                spec.prior_min = utils.SERSIC_N_MIN

    _DEFAULT_PARAMETERS = [
        ParameterSpec('amplitude', r'$A$',                    r'$A$',
                      'TruncatedNormal'),
        ParameterSpec('r_eff',    r'$r_{\rm e}$ [px]',        r'$r_{\rm e}$',
                      'TruncatedNormal'),
        ParameterSpec('n',        r'$n$',                     r'$n$',
                      'TruncatedNormal'),
        ParameterSpec('PA_morph', r'PA$_{\rm morph}$ [deg]',  r'PA$_{\rm morph}$',
                      'Normal'),
        ParameterSpec('xc_morph', r'$x_0$ [px]',              r'$x_0$',
                      'Normal'),
        ParameterSpec('yc_morph', r'$y_0$ [px]',              r'$y_0$',
                      'Normal'),
    ]

    def adjust_for_observation(self, morph_params: dict, theta_rot_deg: float,
                               center: float) -> dict:
        """Rotate PA_morph and centroids into this observation's frame."""
        import jax.numpy as jnp
        theta_rad = jnp.radians(theta_rot_deg)
        obs_params = dict(morph_params)
        # PA is measured from +y towards +x, so the clockwise rotate_coords(theta)
        # applied to the centroids below turns it by +theta
        obs_params['PA_morph'] = morph_params['PA_morph'] + theta_rot_deg
        xc_obs, yc_obs = utils.rotate_coords(
            morph_params['xc_morph'], morph_params['yc_morph'],
            center, center, theta_rad,
        )
        obs_params['xc_morph'] = xc_obs
        obs_params['yc_morph'] = yc_obs
        return obs_params

    def sample(self) -> dict:
        return self._sample()

    def sample_without_amplitude(self) -> dict:
        """Sample all parameters except amplitude (used in multi-obs fitting)."""
        from .param_spec import sample_specs
        specs = [s for s in self.parameters if s.name != 'amplitude']
        return sample_specs(specs)

    def generate_flux_map(self, morph_params: dict, shared_params: dict,
                          image_shape: int, factor: int) -> jnp.ndarray:
        amplitude = morph_params['amplitude']
        r_eff     = morph_params['r_eff']
        n         = morph_params['n']
        PA_morph  = morph_params['PA_morph']
        xc_morph  = morph_params['xc_morph']
        yc_morph  = morph_params['yc_morph']
        i         = shared_params['i']

        ellip = 1.0 - utils.compute_axis_ratio(inc=i, q0=0.2)
        # pixel-integrated Gaussian-mixture Sersic on the subpixel-centred model grid
        return utils.sersic_image(image_shape, factor, amplitude, r_eff, n,
                                  xc_morph, yc_morph, ellip,
                                  (90.0 - PA_morph) * jnp.pi / 180.0)


class PixelMorphology(MorphologyModel):
    """Non-parametric morphology: the intrinsic line map, pixel by pixel.

        F = A * w / sum(w),   w = max(T, floor * max T)^gamma * exp(delta) * S

    T is a template image (e.g. the direct image in the filter containing the line),
    S a support mask (flux is exactly zero outside it) and delta a smooth
    log-correction, sampled non-centred as delta = sigma_delta * K @ z with
    z ~ N(0, 1) on the support pixels and K a Gaussian smoothing matrix of width
    corr_len (utils.gaussian_kernel_matrix): a GP prior with Var(delta) = sigma_delta^2
    and correlation exp(-d^2 / 4 corr_len^2). gamma sharpens (> 1) or broadens (< 1)
    the template: ln gamma ~ N(ln gamma_psf, 0.5), where gamma_psf (given the native-pixel
    psf) is the gamma for which T^gamma convolved with the PSF best matches T.

    The map lives on the native grid (geko's grism pixels) in a frame rotated by
    theta_map (deg) from the reference/sky frame, with the same convention as
    adjust_for_observation (frame = rotate_coords(sky, theta)). Choosing theta_map
    equal to the observations' theta_rot means no rotation is needed in sampling.

    Each observation gets the map rotated by theta_obs - theta_map and upsampled to
    the model subgrid with bilinear interpolation (utils.rotate_upsample_flux_map).
    With free pixel values this reproduces any source with sigma >= 1 native px
    exactly after the PSF; unresolved clumps leave ~3% of the peak.

    Derived summaries (numpyro deterministic sites, reference frame):
    xc_morph, yc_morph (flux-weighted centroid), PA_morph (major axis from second
    moments, geko PA convention), r_eff and r_90 (semi-major axes of the elliptical
    apertures enclosing 50% / 90% of the flux, centred on the flux centroid with
    the kinematic PA and the axis ratio q(i, q0=0.2) of the Sersic model, so r_eff
    is defined as the Sersic r_eff; the centroid is far better determined than the
    kinematic centre, whose offsets would inflate r_eff).
    """

    derived_names = ['r_eff', 'r_90', 'xc_morph', 'yc_morph', 'PA_morph']

    _DEFAULT_PARAMETERS = [
        ParameterSpec('amplitude', r'$A$', r'$A$', 'TruncatedNormal'),
        ParameterSpec('log_gamma', r'$\ln\gamma$', r'$\ln\gamma$', 'Normal', prior_mu=0.0, prior_std=0.5),
    ]

    def __init__(self, template, support=None, floor=0.02, sigma_delta=1.0, corr_len=1.0,
                 theta_map=0.0, psf=None):
        super().__init__()
        T = np.asarray(template, dtype=float)
        if T.ndim != 2 or T.shape[0] != T.shape[1]:
            raise ValueError(f"template must be a square 2D array, got shape {T.shape}")
        S = np.ones_like(T, dtype=bool) if support is None else np.asarray(support, dtype=bool)
        if S.shape != T.shape or not S.any():
            raise ValueError("support must have the template's shape and contain pixels")

        peak = T[S].max()
        if not peak > 0:
            raise ValueError("template has no positive flux inside the support")
        T_used = np.where(S, np.maximum(T, floor * peak), 0.0)

        self.n = T.shape[0]
        self.template = T
        self.support = S
        self.floor = floor
        self.sigma_delta = float(sigma_delta)
        self.corr_len = float(corr_len)
        self.theta_map = float(theta_map)

        rows, cols = np.nonzero(S)
        self._rows, self._cols = rows, cols
        self.n_free = len(rows)
        self._K = jnp.asarray(utils.gaussian_kernel_matrix(cols, rows, self.corr_len))
        self._log_T = jnp.asarray(np.log(np.where(S, T_used / peak, 1.0)))
        self._S = jnp.asarray(S, dtype=float)

        self.gamma_psf = 1.0
        if psf is not None:
            from scipy.signal import fftconvolve
            from scipy.optimize import minimize_scalar
            T_n = np.where(S, T_used, 0.0) / T_used[S].sum()
            P = np.asarray(psf) / np.sum(psf)
            mismatch = lambda g: np.sum((fftconvolve(np.asarray(self.normalized_map(0.0, np.log(g))), P, mode='same') - T_n) ** 2)
            self.gamma_psf = float(minimize_scalar(mismatch, bounds=(0.3, 6.0), method='bounded').x)
        for spec in self.parameters:
            if spec.name == 'log_gamma':
                spec.prior_mu = float(np.log(self.gamma_psf))

    # --- sampling --------------------------------------------------------------
    def _sample_map(self, params):
        z = numpyro.sample('pix_z', dist.Normal(0.0, 1.0).expand([self.n_free]))
        delta = self.sigma_delta * (self._K @ z)
        log_delta = jnp.zeros((self.n, self.n)).at[self._rows, self._cols].set(delta)
        params['log_delta'] = numpyro.deterministic('log_delta', log_delta)
        return params

    def sample(self) -> dict:
        return self._sample_map(self._sample())

    def sample_without_amplitude(self) -> dict:
        from .param_spec import sample_specs
        specs = [s for s in self.parameters if s.name != 'amplitude']
        return self._sample_map(sample_specs(specs))

    # --- map ------------------------------------------------------------------
    def normalized_map(self, log_delta, log_gamma=0.0):
        """Map-frame native flux map normalised to unit total flux."""
        w = jnp.exp(jnp.exp(log_gamma) * self._log_T + log_delta) * self._S
        return w / jnp.sum(w)

    def adjust_for_observation(self, morph_params: dict, theta_rot_deg: float,
                               center: float) -> dict:
        """The map is rotated in generate_flux_map; only record the observation angle."""
        obs_params = dict(morph_params)
        obs_params['theta_obs'] = theta_rot_deg
        return obs_params

    def generate_flux_map(self, morph_params: dict, shared_params: dict,
                          image_shape: int, factor: int) -> jnp.ndarray:
        """Flux per model subpixel in the frame theta_obs (deg; the reference/sky
        frame when absent), with total flux morph_params['amplitude']."""
        if image_shape != self.n:
            raise ValueError(f"image_shape {image_shape} != template size {self.n}")
        F = morph_params['amplitude'] * self.normalized_map(morph_params['log_delta'],
                                                            morph_params.get('log_gamma', 0.0))
        theta_rel = float(morph_params.get('theta_obs', 0.0)) - self.theta_map
        return utils.rotate_upsample_flux_map(F, np.radians(theta_rel), factor)

    # --- derived summaries ----------------------------------------------------
    def derived_summaries(self, log_delta, PA, i, factor, log_gamma=0.0):
        """Morphology summaries in the reference frame (see class docstring)."""
        n = self.n
        c = (n - 1) / 2.0
        th = jnp.radians(self.theta_map)
        F = self.normalized_map(log_delta, log_gamma)

        idx = jnp.arange(n, dtype=float)
        Xn, Yn = jnp.meshgrid(idx, idx)
        xc_m = jnp.sum(F * Xn)
        yc_m = jnp.sum(F * Yn)
        dx, dy = Xn - xc_m, Yn - yc_m
        Ixx, Iyy, Ixy = jnp.sum(F * dx**2), jnp.sum(F * dy**2), jnp.sum(F * dx * dy)
        phi = 0.5 * jnp.degrees(jnp.arctan2(2 * Ixy, Ixx - Iyy))   # major axis from +x, CCW
        PA_map = 90.0 - phi                                          # geko PA (as sersic_image)

        xc_ref, yc_ref = utils.rotate_coords(xc_m, yc_m, c, c, -th)
        PA_ref = jnp.mod(PA_map - self.theta_map, 180.0)

        # disk-plane radii on the subpixel grid of the map frame
        F_high = utils.rotate_upsample_flux_map(F, 0.0, factor)
        Xs = utils.subpixel_grid(n, factor, xc_m)
        Ys = utils.subpixel_grid(n, factor, yc_m)
        X, Y = jnp.meshgrid(Xs, Ys)
        # same apertures as the Sersic r_eff: axis ratio of an inclined disk with
        # intrinsic thickness q0 = 0.2 (SersicMorphology.generate_flux_map)
        r = utils.elliptical_radius(X, Y, PA + self.theta_map, utils.compute_axis_ratio(inc=i, q0=0.2))
        r_eff = utils.half_light_radius(F_high, r, 0.5)
        r_90 = utils.half_light_radius(F_high, r, 0.9)
        return {'r_eff': r_eff, 'r_90': r_90, 'xc_morph': xc_ref, 'yc_morph': yc_ref,
                'PA_morph': PA_ref}

    def record_derived(self, morph_params, shared_params, image_shape, factor):
        vals = self.derived_summaries(morph_params['log_delta'], shared_params['PA'],
                                      shared_params['i'], factor, morph_params.get('log_gamma', 0.0))
        for name in self.derived_names:
            numpyro.deterministic(name, vals[name])
        return vals


MORPH_REGISTRY = {
    'Sersic': SersicMorphology,
    'Pixel': PixelMorphology,
}
