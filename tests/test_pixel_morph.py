"""
PixelMorphology: the non-parametric (pixel-by-pixel) line-map model.

Ground truth for the geometry is the Sersic renderer + SersicMorphology's
adjust_for_observation, whose rotation convention test_rotation_consistency
checks against an analytic sky model.
"""
import numpy as np
import pytest
import jax
import jax.numpy as jnp
from scipy.ndimage import gaussian_filter

from geko import utils, wcs_utils
from geko import preprocess as pre
from geko.morph_models import SersicMorphology, PixelMorphology

N = 31
F = 5
C = (N - 1) / 2
SKY = dict(amplitude=1.0, r_eff=4.0, n=1.0, PA_morph=30.0, xc_morph=16.0, yc_morph=14.5)
INC = 60.0
THETA_MAP = 324.42
PSF_SIGMA = 1.1          # native px, ~ the NIRCam LW PSF core (FWHM ~2.6 grism px)


def _sersic_native(theta_obs):
	obs = SersicMorphology().adjust_for_observation(SKY, theta_obs, C)
	hi = SersicMorphology().generate_flux_map(obs, {'i': INC}, N, F)
	return np.asarray(hi).reshape(N, F, N, F).sum((1, 3))


def _pixel_model(**kw):
	template = _sersic_native(THETA_MAP)
	return PixelMorphology(template, support=None, floor=1e-8, theta_map=THETA_MAP, **kw)


def test_upsample_conserves_flux():
	rng = np.random.default_rng(1)
	img = np.zeros((N, N))
	img[5:-5, 5:-5] = rng.uniform(0, 1, (N - 10, N - 10))
	img = jnp.asarray(img)
	for theta in (0.0, np.radians(37.0)):
		hi = utils.rotate_upsample_flux_map(img, theta, F)
		assert hi.shape == (N * F, N * F)
		assert abs(float(hi.sum()) / float(img.sum()) - 1) < 2e-3


BROAD = dict(amplitude=1.0, r_eff=6.0, n=0.65, PA_morph=30.0, xc_morph=16.0, yc_morph=14.5)


def _sersic_hi(params, theta_obs):
	obs = SersicMorphology().adjust_for_observation(params, theta_obs, C)
	return np.asarray(SersicMorphology().generate_flux_map(obs, {'i': INC}, N, F))


def _psf_bin(hi):
	return gaussian_filter(hi, PSF_SIGMA * F, mode='constant').reshape(N, F, N, F).sum((1, 3))


@pytest.mark.parametrize('theta_obs', [THETA_MAP, THETA_MAP + 0.005, THETA_MAP + 90.0, 0.0])
def test_pixel_map_matches_sersic_in_every_frame(theta_obs):
	"""Template = a broad Sersic binned to native pixels in the map frame, delta = 0:
	in any observation frame the Pixel model matches the Sersic model adjusted to
	that frame, after a PSF on the model subgrid and binning to native pixels.
	(Geometry check: the binned template is not the best Pixel representation --
	free pixel values reproduce sigma >= 1 px sources exactly -- so a ~2% residual
	from binning / interpolation remains; a wrong rotation sense is off by >50%.)"""
	template = _sersic_hi(BROAD, THETA_MAP).reshape(N, F, N, F).sum((1, 3))
	pm = PixelMorphology(template, None, floor=1e-8, theta_map=THETA_MAP)
	params = pm.adjust_for_observation({'amplitude': 1.0, 'log_delta': jnp.zeros((N, N))}, theta_obs, C)
	hi = np.asarray(pm.generate_flux_map(params, {'i': INC}, N, F))
	assert abs(hi.sum() - 1) < 2e-3
	ref = _psf_bin(_sersic_hi(BROAD, theta_obs))
	err = np.abs(_psf_bin(hi) - ref).max() / ref.max()
	assert err < 0.03, err


def test_normalisation_support_floor_and_negative_template():
	T = np.full((N, N), -0.1)                       # noisy, mostly negative
	T[12:19, 12:19] = 1.0
	S = np.zeros((N, N), bool)
	S[10:21, 10:21] = True
	pm = PixelMorphology(T, S, floor=0.05, theta_map=0.0)
	m = np.asarray(pm.normalized_map(jnp.zeros((N, N))))
	assert np.all(m >= 0) and abs(m.sum() - 1) < 1e-12
	assert np.all(m[~S] == 0)
	# negative template pixels inside the support sit at the floor
	ring = S.copy(); ring[12:19, 12:19] = False
	np.testing.assert_allclose(m[ring] / m[15, 15], 0.05)
	with pytest.raises(ValueError):
		PixelMorphology(-np.ones((N, N)), None)


def test_kernel_matrix_unit_variance_and_correlation():
	yy, xx = np.mgrid[0:15, 0:15]
	K = utils.gaussian_kernel_matrix(xx.ravel(), yy.ravel(), 1.0)
	np.testing.assert_allclose((K**2).sum(1), 1.0)
	cov = K @ K.T
	i = 7 * 15 + 7                                   # centre pixel, neighbour at d = 1
	assert abs(cov[i, i + 1] - np.exp(-1 / 4)) < 0.01
	np.testing.assert_array_equal(utils.gaussian_kernel_matrix([0, 1], [0, 0], 0.0), np.eye(2))


def test_gradients_finite():
	pm = _pixel_model()

	def f(ld):
		p = pm.adjust_for_observation({'amplitude': 2.0, 'log_delta': ld}, THETA_MAP + 10.0, C)
		return jnp.sum(pm.generate_flux_map(p, {}, N, F) ** 2)

	g = jax.grad(f)(jnp.zeros((N, N)))
	assert np.all(np.isfinite(np.asarray(g))) and np.any(np.asarray(g) != 0)


def test_derived_summaries_recover_sersic():
	"""Centroid, PA_morph and disk-plane r_eff of a Sersic template (kinematic geometry
	consistent with the Sersic: PA_kin = PA_morph, i from its axis ratio)."""
	pm = _pixel_model()
	d = pm.derived_summaries(jnp.zeros((N, N)), SKY['PA_morph'], INC,
	                         SKY['xc_morph'], SKY['yc_morph'], F)
	assert abs(float(d['xc_morph']) - SKY['xc_morph']) < 0.05
	assert abs(float(d['yc_morph']) - SKY['yc_morph']) < 0.05
	dPA = (float(d['PA_morph']) - SKY['PA_morph'] + 90) % 180 - 90
	assert abs(dPA) < 1.0, d['PA_morph']
	# The delta = 0 map is the binned template seen through the bilinear tent, which
	# broadens it slightly (~5% in r_eff here); in a fit the free pixel values absorb it.
	assert abs(float(d['r_eff']) / SKY['r_eff'] - 1) < 0.08, d['r_eff']
	assert float(d['r_90']) > float(d['r_eff'])


def test_disk_plane_half_light_radius_estimator():
	"""The r_eff estimator itself, on the exact subpixel Sersic in the sky frame
	(apertures with the Sersic axis ratio, so it recovers the Sersic r_eff)."""
	hi = _sersic_hi(SKY, 0.0)
	X, Y = np.meshgrid(utils.subpixel_grid(N, F, SKY['xc_morph']), utils.subpixel_grid(N, F, SKY['yc_morph']))
	r = utils.elliptical_radius(X, Y, SKY['PA_morph'], utils.compute_axis_ratio(inc=INC, q0=0.2))
	assert abs(float(utils.half_light_radius(jnp.asarray(hi), r)) / SKY['r_eff'] - 1) < 0.02


@pytest.mark.parametrize('theta', [0.0, THETA_MAP])
def test_reference_grid_wcs_orientation(theta):
	"""Grid pixel (x, y) sits at reference pixel rotate_coords(x, y, c, c, -theta),
	with the reference frame of wcs_utils (+x = West, +y = North)."""
	ra0, dec0 = 64.00131, -24.15210
	w = pre.reference_grid_wcs(ra0, dec0, N, theta)
	for x, y in [(C, C), (20.0, 11.0), (3.0, 27.0)]:
		sky = w.pixel_to_world(x, y)
		from astropy.wcs import WCS
		ref = pre.reference_grid_wcs(ra0, dec0, N, 0.0)
		dx, dy = wcs_utils.sky_to_reference_pixel_offset(ref, *ref.world_to_pixel(sky), ra0, dec0,
		                                                 wcs_utils.GRISM_PIXEL_SCALE_ARCSEC)
		xr, yr = utils.rotate_coords(x, y, C, C, -np.radians(theta))
		assert abs(C + dx - float(xr)) < 1e-6 and abs(C + dy - float(yr)) < 1e-6
	# at theta = 0, +x is West and +y is North
	from astropy.coordinates import SkyCoord
	import astropy.units as u
	w0 = pre.reference_grid_wcs(ra0, dec0, N, 0.0)
	east = w0.world_to_pixel(SkyCoord((ra0 + 1e-4) * u.deg, dec0 * u.deg))
	north = w0.world_to_pixel(SkyCoord(ra0 * u.deg, (dec0 + 1e-4) * u.deg))
	assert east[0] < C and abs(east[1] - C) < 1e-3
	assert north[1] > C and abs(north[0] - C) < 1e-3
