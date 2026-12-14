"""
starred_deconv.py -- optional deconvolved template for geko's Pixel morphology (not the default).

Needs the STARRED package (pip install starred-astro). Settings as tested on SAPPHIRES 15941
(lambda_scales 3, correlated-noise weights, debias 0.3).
Step 1: narrow PSF from a PSF model image (0.03"/px), fitted as a noiseless "star".
Step 2: deconvolution of the cutout (SCI, ERR; WCS in SCI) with that narrow PSF.
Writes <out_dir>/<cutout>_starred_ls<lambda_scales>...fits: SCI (template, smoothed to
--template_fwhm), DECONV, MODEL, RESID, NARROW_PSF and RAW (the input SCI, on which geko
detects the support), plus a .png.
Usage:
    python starred_deconv.py --image cutouts/15941_F444W.fits --psf psfs/mpsf_f444w.fits
then in the geko run script:
    cfg.pixel_morph.update(template_path='cutouts/15941_F444W_starred_ls3_corr_db0.3.fits', floor=0.005)
"""
import argparse
import os
from copy import deepcopy

import jax
jax.config.update('jax_enable_x64', True)
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import smplotlib  # noqa: F401
from astropy.io import fits
from scipy.ndimage import gaussian_filter, binary_dilation
from astropy.visualization import ImageNormalize, AsinhStretch

from starred.psf.psf import PSF
from starred.psf.parameters import ParametersPSF
from starred.procedures.psf_routines import run_multi_steps_PSF_reconstruction
from starred.deconvolution.deconvolution import setup_model
from starred.deconvolution.loss import Loss as decLoss
from starred.deconvolution.parameters import ParametersDeconv
from starred.utils.noise_utils import propagate_noise, decompose
from starred.optim.optimization import Optimizer

ap = argparse.ArgumentParser()
ap.add_argument('--image', required=True, help='cutout with SCI/ERR at 0.03"/px, larger than the geko model grid')
ap.add_argument('--psf', required=True, help='PSF model image at the cutout pixel scale')
ap.add_argument('--out_dir', default=None, help='default: the cutout directory')
ap.add_argument('--size', type=int, default=96, help='cutout/PSF stamp size in 0.03" px')
ap.add_argument('--sub', type=int, default=2, help='subsampling factor')
ap.add_argument('--psf_noise', type=float, default=1e-3, help='noise of the PSF "star", fraction of its peak')
ap.add_argument('--lambda_scales', type=float, default=3.0)
ap.add_argument('--lambda_hf', type=float, default=1000.0)
ap.add_argument('--n_iter', type=int, default=3000)
ap.add_argument('--lr', type=float, default=1e-2)
ap.add_argument('--corr_noise', type=int, default=1, help='1: rescale W for the correlated mosaic noise')
ap.add_argument('--debias', type=float, default=0.3, help='<1: second pass with W x debias on the >5 sigma detection')
ap.add_argument('--template_fwhm', type=float, default=0.06, help='SCI = deconvolved image smoothed to this FWHM ["] (geko template)')
ap.add_argument('--bkg_r', type=float, default=30, help='background pixels for the noise autocorrelation: r > bkg_r px, sources masked')
args = ap.parse_args()
n, sub = args.size, args.sub
image = args.image
stem = os.path.basename(image)[:-5]
out_dir = args.out_dir or os.path.dirname(os.path.abspath(image))
tag = f'_ls{args.lambda_scales:g}' + (f'_hf{args.lambda_hf:g}' if args.lambda_hf != 1000 else '')
os.makedirs(out_dir, exist_ok=True)


def crop(a, c):
    return np.array(a[c - n // 2:c - n // 2 + n, c - n // 2:c - n // 2 + n], dtype=float)


# ---- step 1: narrow PSF
psf_full = fits.getdata(args.psf)
star = crop(psf_full, psf_full.shape[0] // 2)
star = (star / star.max() * 100.)[None]
sig2_star = np.full_like(star, (args.psf_noise * 100.)**2)
psf_model = PSF(image_size=n, number_of_sources=1, upsampling_factor=sub, convolution_method='fft', include_moffat=True)
kw_init, kw_fixed, kw_up, kw_down = psf_model.smart_guess(star, fixed_background=False)
psf_par = ParametersPSF(kw_init, kw_fixed, kwargs_up=kw_up, kwargs_down=kw_down)
psf_model, psf_par, psf_loss, kw_list, _, _ = run_multi_steps_PSF_reconstruction(
    star, psf_model, psf_par, sig2_star, lambda_scales=2.0, lambda_hf=2.0, lambda_positivity=0.,
    method_noise='MC', optim_list=['l-bfgs-b', 'adabelief'],
    kwargs_optim_list=[{'maxiter': 50}, {'max_iterations': 2000, 'progress_bar': True}])
kw_psf = kw_list[-1]
s = np.array(psf_model.get_narrow_psf(**kw_psf, norm=True))
psf_resid = star[0] - np.array(psf_model.model(**kw_psf)[0])
print(f'PSF fit: max |resid| / peak = {np.abs(psf_resid).max() / 100:.2e}')

# ---- step 2: deconvolution
with fits.open(image) as hd:
    c = hd['SCI'].data.shape[0] // 2
    sci, err, hdr = crop(hd['SCI'].data, c), crop(hd['ERR'].data, c), hd['SCI'].header.copy()
norm = sci.max() / 100.
data, sig2 = (sci / norm)[None], (err / norm)[None]**2
model, kw_init, kw_up, kw_down, kw_fixed = setup_model(data, sig2, s[None], np.array([]), np.array([]), sub)
par = ParametersDeconv(kw_init, kw_fixed, kwargs_up=kw_up, kwargs_down=kw_down)
W = propagate_noise(model, np.sqrt(sig2), kw_init, wavelet_type_list=['starlet'], method='MC', num_samples=500,
                    seed=1, likelihood_type='chi2', verbose=False, upsampling_factor=sub)[0]
if args.corr_noise:
    # STARRED's W assumes white noise; the drizzled mosaic noise is correlated. Measure the background
    # autocorrelation (galaxy masked), draw correlated noise with that power spectrum, and rescale W per
    # starlet scale by std(correlated) / std(white) pushed through the same operators as propagate_noise.
    full = np.array(fits.getdata(image, 'SCI'), float)
    yy, xx = np.indices(full.shape)
    src = gaussian_filter(full, 1.5) > 3 * np.median(err) * 0.45   # 0.45: noise reduction of the 1.5 px smoothing
    m = (np.hypot(xx - full.shape[1] // 2, yy - full.shape[0] // 2) > args.bkg_r) & ~binary_dilation(src, iterations=3)
    b = np.where(m, full - full[m].mean(), 0.)
    R = 8
    C = np.zeros((n, n))
    for dy in range(-R, R + 1):
        for dx in range(-R, R + 1):
            p = np.roll(b, (dy, dx), (0, 1)) * b
            mm = np.roll(m, (dy, dx), (0, 1)) & m
            C[dy % n, dx % n] = p[mm].mean()
    C /= C[0, 0]
    amp = np.sqrt(np.clip(np.fft.fft2(C).real, 0, None))
    print('noise autocorrelation, lags 1-4 (x):', np.round(C[0, 1:5], 2))
    kern = np.array(model.psf[0]) / np.array(model.psf[0]).sum()
    nsc = int(np.log2(n * sub))
    rng = np.random.default_rng(1)
    reals = {'white': [], 'corr': []}
    for _ in range(300):
        w = rng.standard_normal((n, n))
        for key, x in (('white', w), ('corr', np.fft.ifft2(amp * np.fft.fft2(w)).real)):
            x = np.kron(x / np.sqrt(sig2[0]), np.ones((sub, sub)))
            reals[key].append(np.array(decompose(model._convolve(x, kern), nsc)))
    ratio = np.median(np.std(reals['corr'], 0) / np.std(reals['white'], 0), axis=(1, 2))
    print('W boost per starlet scale:', np.round(ratio, 2))
    W = W * ratio[:, None, None]
    tag += '_corr'
loss =decLoss(data, model, par, sig2, regularization_terms='l1_starlet',
               regularization_strength_scales=args.lambda_scales, regularization_strength_hf=args.lambda_hf, W=W)
Optimizer(loss, par, method='adabelief').minimize(max_iterations=args.n_iter, restart_from_init=True,
                                                   init_learning_rate=args.lr)
if args.debias < 1:
    # L1 shrinks bright features by ~lambda*sigma: refit with W scaled by `debias` where the data are
    # detected at > 5 sigma (dilated), starting from the first solution; background regularisation unchanged
    det = binary_dilation(gaussian_filter(sci, 1.0) > 5 * err, iterations=2)
    W = W * np.where(np.kron(det, np.ones((sub, sub))), args.debias, 1.)[None]
    loss = decLoss(data, model, par, sig2, regularization_terms='l1_starlet',
                   regularization_strength_scales=args.lambda_scales, regularization_strength_hf=args.lambda_hf, W=W)
    Optimizer(loss, par, method='adabelief').minimize(max_iterations=args.n_iter, restart_from_init=False,
                                                       init_learning_rate=args.lr)
    tag += f'_db{args.debias:g}'
kw = deepcopy(par.best_fit_values(as_kwargs=True))
recon = np.array(model.model(kw)[0]) * norm
_, h = model.getDeconvolved(kw, 0)
h = np.array(h) * norm
resid = (sci - recon) / err
print(f'reduced chi2 {float(loss.reduced_chi2(kw)):.3f}; flux data {sci.sum():.4g}, model {recon.sum():.4g}, '
      f'deconvolved {h.sum():.4g}')


def r_half(img, scale):
    yy, xx = np.indices(img.shape)
    im = np.clip(img, 0, None)
    xc, yc = (im * xx).sum() / im.sum(), (im * yy).sum() / im.sum()
    r = np.hypot(xx - xc, yy - yc).ravel()
    o = np.argsort(r)
    return r[o][np.searchsorted(np.cumsum(im.ravel()[o]), im.sum() / 2)] * scale


print(f'circular half-light radius ["]: data {r_half(sci, 0.03):.3f}, deconvolved {r_half(h, 0.03 / sub):.3f}')

# ---- outputs
x0 = c - n // 2
hdr['CRPIX1'] = (hdr['CRPIX1'] - x0 - 0.5) * sub + 0.5
hdr['CRPIX2'] = (hdr['CRPIX2'] - x0 - 0.5) * sub + 0.5
for k in ('CDELT1', 'CDELT2', 'CD1_1', 'CD1_2', 'CD2_1', 'CD2_2'):
    if k in hdr:
        hdr[k] /= sub
sci_t = gaussian_filter(h, np.sqrt(max(args.template_fwhm**2 - 0.03**2, 0)) / 2.355 / (0.03 / sub))
fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(sci_t, hdr, name='SCI'), fits.ImageHDU(h, hdr, name='DECONV'),
              fits.ImageHDU(recon, name='MODEL'), fits.ImageHDU(resid, name='RESID'),
              fits.ImageHDU(s, name='NARROW_PSF'),
              fits.ImageHDU(fits.getdata(image, 'SCI'), fits.getheader(image, 'SCI'), name='RAW')]).writeto(
    os.path.join(out_dir, f'{stem}_starred{tag}.fits'), overwrite=True)

fig, axes = plt.subplots(1, 5, figsize=(17, 3.8))
nrm = ImageNormalize(vmin=-2 * np.median(err), vmax=sci.max(), stretch=AsinhStretch(0.1))
ext, ext_s = [0, n, 0, n], [0, n, 0, n]
for ax, img, title, e, nm in [
        (axes[0], sci, 'F444W data', ext, nrm),
        (axes[1], h, 'deconvolved', ext_s, ImageNormalize(vmin=-2 * np.median(err) / sub**2, vmax=h.max(), stretch=AsinhStretch(0.1))),
        (axes[2], recon, 'reconvolved model', ext, nrm),
        (axes[3], resid, r'(data $-$ model)/$\sigma$', ext, None),
        (axes[4], s, 'narrow PSF', ext_s, ImageNormalize(stretch=AsinhStretch(0.05)))]:
    kws = dict(vmin=-3, vmax=3, cmap='RdBu_r') if nm is None else dict(norm=nm, cmap='magma')
    im = ax.imshow(img, origin='lower', extent=e, **kws)
    ax.set_title(title, fontsize=11)
    ax.set_xticks([]); ax.set_yticks([])
fig.colorbar(im, ax=axes[4], fraction=0.046)
fig.suptitle(f'{stem} STARRED (sub {sub}, $\\lambda_s$={args.lambda_scales}, $\\lambda_{{hf}}$={args.lambda_hf})',
             fontsize=12)
fig.tight_layout()
fig.savefig(os.path.join(out_dir, f'{stem}_starred{tag}.png'), dpi=130)
print('saved', os.path.join(out_dir, f'{stem}_starred{tag}.{{fits,png}}'))
