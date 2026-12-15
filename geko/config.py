"""
Configuration system for geko fitting parameters.
"""

__all__ = ["FitConfiguration", "MCMCSettings", "FluxScalingConfig"]

from dataclasses import dataclass, field, asdict
import yaml


@dataclass
class FluxScalingConfig:
    """Configuration for non-parametric intrinsic flux scaling.

    Parameters
    ----------
    mode : str
        'row_wise' — analytical S(y) rescaling in the grism plane (no extra parameters).
        'pixel_wise' — sampled 2D log-scale map in the galaxy frame with smoothness regularisation.
    sigma_reg : float
        Prior width on each log-scale pixel (pixel_wise only). Controls how far each
        pixel's scale can deviate from 1. Default 0.3 (~30% amplitude freedom).
    sigma_smooth : float
        Width of the smoothness penalty on adjacent-pixel differences (pixel_wise only).
        Smaller values enforce smoother scale maps. Should be <= sigma_reg. Default 0.1.
    """
    mode: str = 'pixel_wise'
    sigma_reg: float = 0.3
    sigma_smooth: float = 0.1


@dataclass
class MCMCSettings:
    """MCMC sampling configuration.

    Parameters
    ----------
    chain_method : str
        How numpyro runs multiple chains: 'parallel' (one chain per device, the
        numpyro default -- falls back to sequential if there are fewer devices
        than chains), 'sequential', or 'vectorized' (all chains vmapped on one
        device; the efficient choice for several chains on a single GPU).
    init_strategy : str
        How each chain is initialised: 'median' (prior median, the historical
        default -- all chains start at essentially the same point), 'uniform'
        (each chain drawn independently from Uniform(-2, 2) in unconstrained
        space, i.e. roughly +-2 sigma for Normal priors and 12-88% of the range
        for bounded priors), 'sample' (each chain drawn from the prior), or
        'uniform_template' (as 'uniform', but the Pixel map starts at the template).
        Use 'uniform' with >= 4 chains to diagnose multimodality.
    """

    num_chains: int = 4
    num_warmup: int = 500
    num_samples: int = 1000
    target_accept_prob: float = 0.8
    max_tree_depth: int = 10
    step_size: float = 0.1
    chain_method: str = 'parallel'
    init_strategy: str = 'median'


@dataclass
class FitConfiguration:
    """Configuration for geko fitting.

    Parameters
    ----------
    mcmc : MCMCSettings
        MCMC sampler settings.
    morphology_model : str
        Name of morphology model from MORPH_REGISTRY (default: 'Sersic').
    rotation_components : list of str
        Ordered list of rotation curve component names from COMPONENT_REGISTRY
        (default: ['Arctan']).
    morph_prior_overrides : dict
        Override morphology ParameterSpec priors. Keys follow the pattern
        {param_name}_{mu|std|min|max}, e.g. 'r_eff_mu', 'n_std', and
        {param_name}_type ('Uniform', 'Normal' or 'TruncatedNormal') changes the
        prior shape. Uniform priors use only min/max, Normal only mu/std; keys
        that have no effect are printed as warnings.
    rot_prior_overrides : dict
        Override rotation component ParameterSpec priors (same key convention).
    geom_prior_overrides : dict
        Override shared kinematic ParameterSpec priors (PA, i, sigma0, v0, etc.).
    fixed_params : dict
        Pin or link parameters. Values can be:
        - float: pin the parameter to that value
        - str: link to another sampled parameter by name

    Examples
    --------
    YAML equivalent::

        morphology_model: Sersic
        rotation_components: [Arctan]
        morph_prior_overrides:
          r_eff_max: 20.0
        rot_prior_overrides:
          Va_max: 400.0
        geom_prior_overrides:
          sigma0_max: 300.0
        fixed_params:
          i: 60.0
    """

    mcmc: MCMCSettings = field(default_factory=MCMCSettings)
    morphology_model: str = 'Sersic'
    rotation_components: list = field(default_factory=lambda: ['Arctan'])
    morph_prior_overrides: dict = field(default_factory=dict)
    rot_prior_overrides: dict = field(default_factory=dict)
    geom_prior_overrides: dict = field(default_factory=dict)
    fixed_params: dict = field(default_factory=dict)
    flux_scaling: FluxScalingConfig = None
    # PixelMorphology settings (morphology_model='Pixel'): template_path (direct
    # image with WCS, covering the model grid; may contain {ID}), smooth_sigma_px,
    # floor, sigma_delta, corr_len, support_nsigma, support_dilate, theta_map.
    # A deconvolved template (examples/starred_deconv.py) carries the raw image as
    # extension RAW, on which the support is then detected; use floor ~0.005 with it.
    pixel_morph: dict = field(default_factory=dict)

    def build_rot_model(self, z_spec=None):
        """Build a CompositeRotationCurve from rotation_components.

        Raises NotImplementedError for any component name not in COMPONENT_REGISTRY,
        so adding a new component is a matter of registering it — nothing else changes.

        Parameters
        ----------
        z_spec : float, optional
            Spectroscopic redshift. Required for mass-based components that need
            a physical scale (kpc/px). Not needed for pure kinematic components
            like Arctan.
        """
        from .rotation_models import COMPONENT_REGISTRY, CompositeRotationCurve

        kpc_per_px = None
        if z_spec is not None:
            from astropy.cosmology import Planck18 as cosmo
            import numpy as np
            kpc_per_px = (0.0629
                          * cosmo.angular_diameter_distance(z_spec).to('kpc').value
                          * np.pi / (180.0 * 3600.0))

        components = []
        for comp_name in self.rotation_components:
            if comp_name not in COMPONENT_REGISTRY:
                raise NotImplementedError(
                    f"Rotation component '{comp_name}' is not yet implemented. "
                    f"Currently supported: {list(COMPONENT_REGISTRY.keys())}"
                )
            cls = COMPONENT_REGISTRY[comp_name]
            comp = cls()
            if cls.NEEDS_PHYSICAL_SCALE:
                if kpc_per_px is None:
                    raise ValueError(
                        f"Component '{comp_name}' requires a physical scale. "
                        f"Pass z_spec to build_rot_model()."
                    )
                comp.kpc_per_px = kpc_per_px
            components.append(comp)
        return CompositeRotationCurve(components)

    def print_summary(self):
        """Print a summary of the configuration."""
        print("Geko Configuration Summary")
        print("=" * 40)
        print(f"  morphology_model:    {self.morphology_model}")
        print(f"  rotation_components: {self.rotation_components}")
        if self.morph_prior_overrides:
            print(f"  morph_prior_overrides: {self.morph_prior_overrides}")
        if self.rot_prior_overrides:
            print(f"  rot_prior_overrides:   {self.rot_prior_overrides}")
        if self.geom_prior_overrides:
            print(f"  geom_prior_overrides:  {self.geom_prior_overrides}")
        if self.fixed_params:
            print(f"  fixed_params:          {self.fixed_params}")
        if self.pixel_morph:
            print(f"  pixel_morph:           {self.pixel_morph}")
        if self.flux_scaling is not None:
            print(f"  flux_scaling:          mode={self.flux_scaling.mode}, "
                  f"sigma_reg={self.flux_scaling.sigma_reg}, "
                  f"sigma_smooth={self.flux_scaling.sigma_smooth}")
        print(f"\nMCMC Settings:")
        for f_name in ('num_chains', 'num_warmup', 'num_samples',
                       'target_accept_prob', 'max_tree_depth', 'step_size',
                       'chain_method', 'init_strategy'):
            print(f"  {f_name}: {getattr(self.mcmc, f_name)}")

    def save(self, filename: str, output_dir: str = None):
        """Save configuration to YAML file."""
        import os, datetime

        config_dict = {
            'morphology_model': self.morphology_model,
            'rotation_components': self.rotation_components,
            'morph_prior_overrides': self.morph_prior_overrides,
            'rot_prior_overrides': self.rot_prior_overrides,
            'geom_prior_overrides': self.geom_prior_overrides,
            'fixed_params': self.fixed_params,
            'flux_scaling': asdict(self.flux_scaling) if self.flux_scaling is not None else None,
            'pixel_morph': self.pixel_morph,
            'mcmc': asdict(self.mcmc),
            '_metadata': {
                'geko_version': '2.0.0',
                'created_at': datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            },
        }

        if not (filename.endswith('.yaml') or filename.endswith('.yml')):
            filename = f"{filename}.yaml"
        if output_dir is not None:
            os.makedirs(output_dir, exist_ok=True)
            filename = os.path.join(output_dir, filename)

        with open(filename, 'w') as f:
            yaml.dump(config_dict, f, default_flow_style=False, indent=2)
        print(f"Configuration saved to {filename}")

    @classmethod
    def load(cls, filename: str) -> 'FitConfiguration':
        """Load configuration from YAML file."""
        with open(filename, 'r') as f:
            d = yaml.safe_load(f)

        d.pop('_metadata', None)
        mcmc_dict = d.pop('mcmc', {})

        fs_dict = d.get('flux_scaling', None)
        fs = FluxScalingConfig(**fs_dict) if fs_dict is not None else None

        cfg = cls(
            morphology_model=d.get('morphology_model', 'Sersic'),
            rotation_components=d.get('rotation_components', ['Arctan']),
            morph_prior_overrides=d.get('morph_prior_overrides', {}),
            rot_prior_overrides=d.get('rot_prior_overrides', {}),
            geom_prior_overrides=d.get('geom_prior_overrides', {}),
            fixed_params=d.get('fixed_params', {}),
            flux_scaling=fs,
            pixel_morph=d.get('pixel_morph', {}) or {},
        )
        if mcmc_dict:
            cfg.mcmc = MCMCSettings(**mcmc_dict)
        return cfg
