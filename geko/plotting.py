"""
All the plotting related functions for the post-processing
	
	
	Written by A L Danhaive: ald66@cam.ac.uk
"""
__all__ = ['plot_disk_summary', 'plot_pp_cornerplot']


import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import corner

LINE_LABELS = {
    'H_alpha': r'H$\alpha$',
    'Halpha':  r'H$\alpha$',
    'Ha':      r'H$\alpha$',
    'H_beta':  r'H$\beta$',
    'Hbeta':   r'H$\beta$',
    'Hb':      r'H$\beta$',
    'OIII':    r'[OIII]',
    'O3':      r'[OIII]',
}
from matplotlib import gridspec
from scipy.constants import c, pi
from jax import image
# import smplotlib
from photutils.segmentation import detect_sources, deblend_sources, make_2dgaussian_kernel, SourceCatalog, SegmentationImage
from photutils.background import Background2D
from astropy.convolution import convolve
from astropy.table import Table
from scipy.special import gammainc, gamma
from scipy.optimize import root_scalar




def plot_image(image, x0, y0, direct_size, limits = None, save_to_folder = None, name = None):
	x = np.linspace(0 - x0, direct_size- 1 - x0, image.shape[1])
	y = np.linspace(0 - y0, direct_size- 1 - y0, image.shape[0])
	X, Y = np.meshgrid(x, y)

	if limits == None:
		limits = image

	fig, ax = plt.subplots(figsize = (8,6))
	cp = ax.pcolormesh(X,Y,image,shading= 'nearest', vmax=limits.max(), vmin=limits.min()) #RdBu
	ax.set_xlabel(r'$\Delta$ RA [px]',fontsize = 20)
	ax.set_ylabel(r'$\Delta$ DEC [px]',fontsize = 20)
	ax.tick_params(axis='both', which='major', labelsize=20)
	ax.tick_params(axis='both', which='minor')
	cbar = fig.colorbar(cp)
	cbar.ax.set_ylabel(r"Flux [a.u.]")
	plt.tight_layout()
	

	if save_to_folder != None:
		plt.savefig('fitting_results/' + save_to_folder + '/' + name + '.png', dpi=300)

	plt.show()
	plt.close()
	
def plot_grism(map, y0, direct_size, wave_space, limits = None, save_to_folder = None, name = None):
	x = wave_space
	y = np.linspace(0 - y0, direct_size- 1 - y0, map.shape[0])
	X, Y = np.meshgrid(x, y)

	if limits == None:
		limits = map

	fig, ax = plt.subplots(figsize = (8,6))
	cp = ax.pcolormesh(X,Y,map,shading= 'nearest', vmax=limits.max(), vmin=limits.min()) #RdBu
	ax.set_xlabel(r'wavelength $[\mu m]$',fontsize = 20)
	ax.set_ylabel(r'$\Delta$ DEC [px]',fontsize = 20)
	ax.tick_params(axis='both', which='major', labelsize=20)
	ax.tick_params(axis='both', which='minor')
	cbar = fig.colorbar(cp)
	cbar.ax.set_ylabel(r"Flux [a.u.]")
	plt.tight_layout()

	if save_to_folder != None:
		plt.savefig('fitting_results/' + save_to_folder + '/' + name + '.png', dpi=300)
	
	plt.show()
	plt.close()

def plot_image_residual(image, model, errors, x0, y0, direct_size,save_to_folder = None, name = None):
	x = np.linspace(0 - x0, direct_size- 1 - x0, image.shape[1])
	y = np.linspace(0 - y0, direct_size- 1 - y0, image.shape[0])
	X, Y = np.meshgrid(x, y)

	fig, ax = plt.subplots(figsize = (8,6))
	cp = ax.pcolormesh(X,Y,(model-image)/image,shading= 'nearest', vmin = -3, vmax  = 3) #RdBu
	ax.set_xlabel(r'$\Delta$ RA [px]',fontsize = 20)
	ax.set_ylabel(r'$\Delta$ DEC [px]',fontsize = 20)
	ax.tick_params(axis='both', which='major', labelsize=20)
	ax.tick_params(axis='both', which='minor')
	cbar = fig.colorbar(cp)
	cbar.ax.set_ylabel(r"Model-image residuals")
	plt.tight_layout()

	if save_to_folder != None:
		plt.savefig('fitting_results/' + save_to_folder + '/' + name + '.png', dpi=300)
	
	plt.show()
	plt.close()

def plot_velocities_nice(kin_model):
	fig, vel_map_ax = plt.subplots(1, 1, figsize=(6, 5))
	#plot the velocity field 
	factor = 1
	x = np.linspace(0 - 15, 31 - 1 - 15, 31)
	y = np.linspace(0 - 15, 31 - 1 - 15, 31)
	X, Y = np.meshgrid(x, y)
	X *= 0.0629/factor#put it in arcseconds
	Y *= 0.0629/factor

	#find the coordinates of the velocity centroid from model_velocities
	# model_velocities = image.resize(kin_model.model_velocities_low, (direct.shape[0]*2, direct.shape[1]*2), method='nearest')
	model_velocities = kin_model.model_velocities_low
	grad_x, grad_y = np.gradient(model_velocities)
	center = np.nanargmax(np.sqrt(grad_y**2 + grad_x**2))
	center = np.unravel_index(center, model_velocities.shape)
	velocites_center = model_velocities[center[0], center[1]]
	# cp = plt.pcolormesh(X[5:26,5:26], Y[5:26,5:26],(model_velocities-velocites_center)[5:26,5:26], shading='nearest', cmap = 'RdBu_r')
	cp = vel_map_ax.pcolormesh(X[5:26,5:26], Y[5:26,5:26],(model_velocities-velocites_center)[5:26,5:26], shading='nearest', cmap = 'RdBu_r')
	vel_map_ax.set_xlabel(r'$\Delta$ RA ["]',fontsize = 5)
	vel_map_ax.set_ylabel(r'$\Delta$ DEC ["]',fontsize = 5)
	vel_map_ax.tick_params(axis='both', which='major', labelsize=5)
	cbar = fig.colorbar(cp, ax = vel_map_ax)
	cbar.ax.set_ylabel('velocity [km/s]', fontsize = 15)
	cbar.ax.tick_params(labelsize = 15)
	vel_map_ax.set_title('Velocity map') #, $v_{rot} = $') # + str(np.round(v_rot)) + ' km/s', fontsize=10)
	# plt.show()

def plot_grism_residual(map, model, errors, y0, direct_size, wave_space,save_to_folder = None, name = None):
	x = wave_space
	y = np.linspace(0 - y0, direct_size- 1 - y0, map.shape[0])
	X, Y = np.meshgrid(x, y)

	fig, ax = plt.subplots(figsize = (8,6))
	cp = ax.pcolormesh(X,Y,(model-map)/errors,shading= 'nearest') #RdBu
	ax.set_xlabel(r'wavelength $[\mu m]$',fontsize = 20)
	ax.set_ylabel(r'$\Delta$ DEC [px]',fontsize = 20)
	ax.tick_params(axis='both', which='major', labelsize=20)
	ax.tick_params(axis='both', which='minor')
	cbar = fig.colorbar(cp)
	cbar.ax.set_ylabel(r"Model-image")
	plt.tight_layout()

	if save_to_folder != None:
		plt.savefig('fitting_results/' + save_to_folder + '/' + name + '.png', dpi=300)

	plt.show()
	plt.close()


def plot_velocity_profile(image, x0, y0, direct_size, velocities, save_to_folder = None, name = None):
	x = np.linspace(0 - x0, direct_size- 1 - x0, velocities.shape[1])
	y = np.linspace(0 - y0, direct_size- 1 - y0, velocities.shape[0])
	X, Y = np.meshgrid(x, y)

	extent = -y0, y0, -x0, x0
	plt.imshow(image, origin = 'lower', extent = extent, cmap = 'binary')
	CS = plt.contour(X,Y,velocities, 7, cmap = 'RdBu_r', origin = 'lower')
	cbar =plt.colorbar(CS)
	plt.tick_params(axis='both', which='major', labelsize=11)
	plt.xlabel(r'$\Delta$ RA [px]',fontsize = 11)
	plt.ylabel(r'$\Delta$ DEC [px]',fontsize = 11)
	cbar.ax.set_ylabel('velocity [km/s]')
	cbar.add_lines(CS)
	plt.tight_layout()

	if save_to_folder != None:
		plt.savefig('fitting_results/' + save_to_folder + '/' + name + '.png', dpi=300)

	plt.show()
	plt.close()

def plot_velocity_map(velocities, mask, x0, y0, direct_size,save_to_folder = None, name = None):
	x = np.linspace(0 - x0, direct_size- 1 - x0, direct_size)
	y = np.linspace(0 - y0, direct_size- 1 - y0, direct_size)
	X, Y = np.meshgrid(x, y)

	if mask.shape[0]!=velocities.shape[0]:
		velocities = image.resize(velocities, (int(velocities.shape[0]/2), int(velocities.shape[1]/2)), method='nearest')

	plt.imshow(np.where(mask ==1, velocities, np.nan), origin = 'lower', cmap = 'RdBu_r')
	plt.xlabel(r'$\Delta$ RA [px]',fontsize = 11)
	plt.ylabel(r'$\Delta$ DEC [px]',fontsize = 11)
	cbar = plt.colorbar()
	cbar.ax.set_ylabel('velocity [km/s]')
	plt.tight_layout()


	if save_to_folder != None:
		plt.savefig('fitting_results/' + save_to_folder + '/' + name + '.png', dpi=300)

	plt.show()
	plt.close()

def plot_summary(image, image_model, image_error, map, map_model, map_error, x0, y0, direct_size, wave_space, title = None, save_to_folder = None, name = None):
	x = np.linspace(0 - x0, direct_size- 1 - x0, image.shape[1])
	y = np.linspace(0 - y0, direct_size- 1 - y0, image.shape[0])
	X, Y = np.meshgrid(x, y)

	fig, axs = plt.subplots(2, 3, figsize=(50, 30))

	cp = axs[0,0].pcolormesh(X,Y,image,shading= 'nearest', vmax=image.max(), vmin=image.min()) #RdBu
	axs[0,0].set_xlabel(r'$\Delta$ RA [px]',fontsize = 30)
	axs[0,0].set_ylabel(r'$\Delta$ DEC [px]',fontsize = 30)
	axs[0,0].tick_params(axis='both', which='major', labelsize=30)
	axs[0,0].tick_params(axis='both', which='minor')
	cbar = fig.colorbar(cp, ax=axs[0,0])
	cbar.ax.set_ylabel(r"Flux [a.u.]")
	cbar.ax.tick_params(labelsize=30)
	axs[0,0].set_title('Observed image', fontsize = 50)
	# plt.tight_layout()

	cp = axs[0,1].pcolormesh(X,Y,image_model,shading= 'nearest', vmax=image.max(), vmin=image.min()) #RdBu
	axs[0,1].set_xlabel(r'$\Delta$ RA [px]',fontsize = 30)
	axs[0,1].set_ylabel(r'$\Delta$ DEC [px]',fontsize = 30)
	axs[0,1].tick_params(axis='both', which='major', labelsize=30)
	axs[0,1].tick_params(axis='both', which='minor')
	cbar = fig.colorbar(cp, ax=axs[0,1])
	cbar.ax.set_ylabel(r"Flux [a.u.]")
	cbar.ax.tick_params(labelsize=30)	
	axs[0,1].set_title('Model image', fontsize = 50)

	cp = axs[0,2].pcolormesh(X,Y,(image_model-image)/image_error,shading= 'nearest') #RdBu
	axs[0,2].set_xlabel(r'$\Delta$ RA [px]',fontsize = 30)
	axs[0,2].set_ylabel(r'$\Delta$ DEC [px]',fontsize = 30)
	axs[0,2].tick_params(axis='both', which='major', labelsize=30)
	axs[0,2].tick_params(axis='both', which='minor')
	cbar = fig.colorbar(cp, ax=axs[0,2])
	cbar.ax.set_ylabel(r"Chi")
	cbar.ax.tick_params(labelsize=30)
	axs[0,2].set_title('Residuals', fontsize = 50)

	x = wave_space
	y = np.linspace(0 - y0, direct_size- 1 - y0, map.shape[0])
	X, Y = np.meshgrid(x, y)

	cp = axs[1,0].pcolormesh(X,Y,map,shading= 'nearest', vmax=map.max(), vmin=map.min()) #RdBu
	axs[1,0].set_xlabel(r'wavelength $[\mu m]$',fontsize = 30)
	axs[1,0].set_ylabel(r'$\Delta$ DEC [px]',fontsize = 30)
	axs[1,0].tick_params(axis='both', which='major', labelsize=30)
	axs[1,0].tick_params(axis='both', which='minor')
	cbar = fig.colorbar(cp, ax=axs[1,0])
	cbar.ax.set_ylabel(r"Flux [a.u.]")
	cbar.ax.tick_params(labelsize=30)
	axs[1,0].set_title('Observed grism', fontsize = 50)

	cp = axs[1,1].pcolormesh(X,Y,map_model,shading= 'nearest', vmax=map.max(), vmin=map.min()) #RdBu
	axs[1,1].set_xlabel(r'wavelength $[\mu m]$',fontsize = 30)
	axs[1,1].set_ylabel(r'$\Delta$ DEC [px]',fontsize = 30)
	axs[1,1].tick_params(axis='both', which='major', labelsize=30)
	axs[1,1].tick_params(axis='both', which='minor')
	cbar = fig.colorbar(cp, ax=axs[1,1])
	cbar.ax.set_ylabel(r"Flux [a.u.]")
	cbar.ax.tick_params(labelsize=30)
	axs[1,1].set_title('Model grism', fontsize = 50)

	cp = axs[1,2].pcolormesh(X,Y,(map_model-map)/map_error,shading= 'nearest') #RdBu
	axs[1,2].set_xlabel(r'wavelength $[\mu m]$',fontsize = 30)
	axs[1,2].set_ylabel(r'$\Delta$ DEC [px]',fontsize = 30)
	axs[1,2].tick_params(axis='both', which='major', labelsize=30)
	axs[1,2].tick_params(axis='both', which='minor')
	cbar = fig.colorbar(cp, ax=axs[1,2])
	cbar.ax.set_ylabel(r'Chi')
	cbar.ax.tick_params(labelsize=30)
	axs[1,2].set_title('Residuals',	fontsize = 50)

	if title != None:
		fig.suptitle(title, fontsize = 100)
		#add a bigger space between title and rest of figure
		fig.subplots_adjust(top=20)


	plt.tight_layout()

	if save_to_folder != None:
		plt.savefig('fitting_results/' + save_to_folder + '/' + name + '.png', dpi=300)

	plt.show()
	plt.close()
	
def make_mask(im, sigma_rms, save_to_folder):
	im_conv = convolve(im, make_2dgaussian_kernel(3.0, size=5))
	# print('pre-bckg')
	bkg = Background2D(im_conv, (15, 15), filter_size=(3, 3), exclude_percentile=90.0)
	segment_map = detect_sources(im_conv, sigma_rms*bkg.background_rms, npixels=10)

	ny, nx = segment_map.shape
	yc, xc = ny / 2, nx / 2

	# Get source properties
	catalog = SourceCatalog(im,segment_map)

	# Step 1: Find segment closest to image center
	min_dist = np.inf
	closest_label = None
	closest_obj = None

	for obj in catalog:
		y, x = obj.ycentroid, obj.xcentroid
		dist = np.sqrt((x - xc)**2 + (y - yc)**2)
		if dist < min_dist:
			min_dist = dist
			closest_label = obj.label
			closest_obj = obj

	# Step 2: Create segmentation map with only the closest segment
	closest_segm_array = np.where(segment_map.data == closest_label, closest_label, 0)
	closest_segm = SegmentationImage(closest_segm_array)

	# Step 3: Compute max radius from centroid
	yc_obj, xc_obj = closest_obj.ycentroid, closest_obj.xcentroid
	yy, xx = np.where(closest_segm.data == closest_label)

	# Compute Euclidean distance from centroid
	r_max = np.max(np.sqrt((xx - xc_obj)**2 + (yy - yc_obj)**2))


	# Projected radial extent along y-axis
	y_extent = np.max(np.abs(yy - yc_obj))

	#plot the image and the segmentation map
	# fig, ax = plt.subplots(1, 2, figsize=(10, 5))
	# ax[0].imshow(im_conv, origin='lower', cmap='Greys_r', interpolation='nearest')
	# ax[0].set_title('Data')
	# #plot the r_max
	# ax[0].add_patch(plt.Circle((xc_obj, yc_obj), r_max, color='red', fill=False, lw=2, label='r_max'))
	# #plot a line of length y_extent along the y axis starting from the center
	# ax[0].plot([xc_obj, xc_obj], [yc_obj - y_extent, yc_obj + y_extent], color='red', lw=2, label='y_extent')

	# ax[1].imshow(closest_segm, origin='lower', cmap='tab20', interpolation='nearest')
	# ax[1].set_title('Segmentation map')

	# #plot the r_max
	# ax[1].add_patch(plt.Circle((xc_obj, yc_obj), r_max, color='red', fill=False, lw=2, label='r_max'))
	# plt.tight_layout()
	# plt.savefig('bboxes/' + str(save_to_folder) + '_bbox.png', dpi=300)
	# # plt.show()
	# plt.close()
	return im_conv, segment_map, r_max, y_extent


def sersic_radius_fraction(r_frac, n, r_eff, frac=0.9):
	"""Solve for r_frac such that it encloses the given light fraction."""
	# Compute b_n, the Sersic coefficient
	b_n = 2 * n - 1 / 3 + 4 / (405 * n) + 46 / (25515 * n**2)  # Approximation
	
	# Compute the light fraction enclosed
	enclosed_frac = gammainc(2 * n, b_n * (r_frac / r_eff) ** (1 / n))
	
	return enclosed_frac - frac  # Find root where this is zero

def compute_r90(n, r_eff):
	"""Find the radius that encloses 90% of the total light."""
	result = root_scalar(sersic_radius_fraction, args=(n, r_eff, 0.9), bracket=[r_eff, 10 * r_eff])
	return result.root if result.converged else None


def plot_disk_summary(obs_map, model_map, obs_error, model_velocities, model_dispersions, v_rot, fluxes_mean, inf_data, wave_space, x0 = 31, y0 = 31, factor = 2 , direct_image_size = 62, save_to_folder = None, name = None,  PA = None, i = None, Va = None, r_t = None, sigma0 = None, obs_radius = None, ellip = None, theta_obs = None, theta_Ha =None, n = None, save_runs_path = None, ID = None, galaxy_model = None, line = None):
	"""
	Create comprehensive summary plot for disk model fitting results.

	Generates a multi-panel figure showing observed and model grism spectra,
	residuals, velocity/dispersion fields, rotation curve, and fit parameters.

	Parameters
	----------
	obs_map : numpy.ndarray
		Observed 2D grism spectrum
	model_map : numpy.ndarray
		Best-fit model grism spectrum
	obs_error : numpy.ndarray
		Observation error map
	model_velocities : numpy.ndarray
		Model velocity field
	model_dispersions : numpy.ndarray
		Model velocity dispersion field
	v_rot : float
		Rotation velocity at effective radius
	fluxes_mean : numpy.ndarray
		Mean flux values from MCMC
	inf_data : arviz.InferenceData
		MCMC inference results
	wave_space : numpy.ndarray
		Wavelength array
	x0, y0 : int, optional
		Center coordinates (default: 31)
	factor : int, optional
		Oversampling factor (default: 2)
	direct_image_size : int, optional
		Direct image size (default: 62)
	save_to_folder : str, optional
		Output folder path for saving figure
	name : str, optional
		Base filename for saving
	PA, i, Va, r_t, sigma0 : float, optional
		Best-fit kinematic parameters
	obs_radius, ellip : float, optional
		Morphological parameters
	theta_obs, theta_Ha : float, optional
		Position angles
	n : float, optional
		Sersic index
	save_runs_path : str, optional
		Base directory for saving
	ID : int, optional
		Source ID for output filenames

	Returns
	-------
	ymin, ymax : float
		Y-axis limits for velocity plot

	Notes
	-----
	Saves figure as '{save_to_folder}_summary.png' if save_to_folder is provided.
	Creates 6-panel plot with grism spectra, residuals, kinematics, and parameters.
	"""
	# plt.show()

	fig = plt.figure(constrained_layout=True)
	fig.set_size_inches(7,5)
	# spec = gridspec.GridSpec(ncols=3, nrows=3,
	# 						width_ratios=[2, 4, 3], wspace=0.2,
	# 						hspace=0.5, height_ratios=[1, 1, 1])
	# gs0 = fig.add_gridspec(3, 3, width_ratios=[4,4,4], height_ratios=[1, 1, 3], hspace = 0.05) #, hspace=10) #lines - columns
	gs0 = fig.add_gridspec(2, 3, width_ratios=[4,4,4], height_ratios=[1, 1], hspace = 0.05) #, hspace=10) #lines - columns
	# gs00 = gs0[0:2].subgridspec(nrows = 3, ncols = 2, width_ratios=[1,2])
	# gs01 = gs0[2].subgridspec(3, 1)

	ax_obs =  fig.add_subplot(gs0[0,0] )
	# x = wave_space
	y = np.linspace(0 - y0, direct_image_size- 1 - y0, obs_map.shape[0])
	x = np.linspace(0 - x0, direct_image_size- 1 - x0, obs_map.shape[1])
	X, Y = np.meshgrid(x, y)
	#put Y in arcseconds
	# Y *= 0.063
	cp = ax_obs.pcolormesh(X, Y, obs_map, shading='nearest',cmap = 'BuPu',
						vmax=obs_map.max(), vmin=obs_map.min())  # RdBu




	# cbar = fig.colorbar(cp, ax=ax_obs)
	# cbar.ax.set_ylabel(r"Flux [a.u.]", fontsize=5)
	# cbar.ax.tick_params(labelsize=5)
	#add a bar in the y direction to show the scale
	ax_obs.plot([0.1, 0.1], [0.37, 0.63], 'k-', lw=2, transform=ax_obs.transAxes)
	ax_obs.text(0.18, 0.5, '0.5"', color = 'black', fontsize = 10, ha='center', va='center', rotation = 90, transform=ax_obs.transAxes)
	ax_obs.set_title('Observed grism', fontsize=10)

	# Add axis arrows using plot
	ax_obs.plot([0.05, 0.15], [0.05, 0.05], '-', lw=2, transform=ax_obs.transAxes, clip_on=False, c = 'mediumblue')  # Horizontal arrow
	ax_obs.plot([0.05, 0.05], [0.05, 0.15], '-', lw=2, transform=ax_obs.transAxes, clip_on=False, c = 'forestgreen')  # Vertical arrow

	# Add labels
	ax_obs.text(0.2, 0.05, "Dispersion", fontsize=10, color="mediumblue",
				ha="left", va="center", transform=ax_obs.transAxes)

	ax_obs.text(0.03, 0.3, "Spatial", fontsize=10, color="forestgreen",
				ha="left", va="center", rotation=90, transform=ax_obs.transAxes)


	#fit the observed data with photutils to get its radius
	# make segmentation map and identify sources
	try:
		im_conv, segment_map, rmax, rmax_proj = make_mask(obs_map, 5, save_to_folder)
	except Exception as e:
		try:
			print("Error in make_mask, trying with lower sigma_rms")
			im_conv, segment_map, rmax, rmax_proj = make_mask(obs_map, 3, save_to_folder)
		except Exception as e:
			try:
				print("Trying with lowest sigma_rms")
				im_conv, segment_map, rmax, rmax_proj = make_mask(obs_map, 1, save_to_folder)
			except Exception as e:
				print("Error in make_mask with all sigma_rms values, setting rmax = 0")
				rmax = 0.0
				rmax_proj = 0.0
	



	# get the source properties
	obs_radius = rmax #already computed in the make_mask function 

	obs_radius_proj = rmax_proj
	obs_radius_ax_scale = obs_radius_proj/obs_map.shape[0]

	re_50 = float(inf_data.posterior['r_eff'].quantile(0.5, dim=["chain", "draw"]).values)
	re_50_minor = re_50*(1-ellip)
	#project it on the y axis using the PA
	re_50_proj = np.maximum(re_50*np.abs(np.cos(np.pi/2- theta_Ha)), re_50_minor)
	re_ax_scale = re_50_proj/obs_map.shape[0]
	ax_obs.axis('off')

	#write the obs_radius and re_50 in a table and save it in a file
	params = ['r_eff', 'r_obs']
	t_empty = np.zeros((len(params), 1))
	res = Table(t_empty.T, names=params)
	res['r_eff'] = re_50
	res['r_obs'] = obs_radius


	# res.write('fitting_results/' + save_to_folder + '/radii', format='ascii', overwrite=True)

	ax_obs.plot([0.1, 0.1], [0.37, 0.63], 'k-', lw=2, transform=ax_obs.transAxes)
	ax_obs.text(0.18, 0.5, '0.5"', color = 'black', fontsize = 10, ha='center', va='center', rotation = 90, transform=ax_obs.transAxes)


	#do the same but for the effective radius
	ax_obs.text(0.75, 0.5, r'$2r_{\text{e}}$', color = 'crimson', fontsize = 10, ha='center', va='center', transform=ax_obs.transAxes)
	ax_obs.plot([0.7, 0.7], [0.5 - re_ax_scale, 0.5 + re_ax_scale], c = 'crimson', lw=2, transform=ax_obs.transAxes)

	ax_obs.text(0.9, 0.5, r'$2r_{\text{obs}}$', color = 'orange', fontsize = 10, ha='center', va='center', transform=ax_obs.transAxes)
	ax_obs.plot([0.8, 0.8], [0.5 - obs_radius_ax_scale, 0.5 + obs_radius_ax_scale], c = 'orange', lw=2, transform=ax_obs.transAxes)

	ax_model = fig.add_subplot(gs0[0,1])
	cp = ax_model.pcolormesh(X, Y, model_map, shading='nearest',cmap = 'BuPu', vmax=obs_map.max(), vmin=obs_map.min())  # RdBu
	# ax_model.set_xlabel(r'wavelength $[\mu m]$', fontsize=5)
	# ax_model.set_ylabel(r'$\Delta$ DEC ["]', fontsize=5)
	# ax_model.tick_params(axis='both', which='major', labelsize=5)
	ax_model.axis('off')
	# cbar = fig.colorbar(cp, ax=ax_model)
	# cbar.ax.set_ylabel(r"Flux [a.u.]", fontsize=5)
	# cbar.ax.tick_params(labelsize=5)

	ax_model.plot([0.1, 0.1], [0.37, 0.63], 'k-', lw=2, transform=ax_model.transAxes)
	ax_model.text(0.18, 0.5, '0.5"', color = 'black', fontsize = 10, ha='center', va='center', rotation = 90, transform=ax_model.transAxes)

	#do the same but for the effective radius
	ax_model.text(0.75, 0.5, r'$2r_{\text{e}}$', color = 'crimson', fontsize = 10, ha='center', va='center', transform=ax_model.transAxes)
	ax_model.plot([0.7, 0.7], [0.5 - re_ax_scale, 0.5 + re_ax_scale], c = 'crimson', lw=2, transform=ax_model.transAxes)

	ax_model.text(0.9, 0.5, r'$2r_{\text{obs}}$', color = 'orange', fontsize = 10, ha='center', va='center', transform=ax_model.transAxes)
	ax_model.plot([0.8, 0.8], [0.5 - obs_radius_ax_scale, 0.5 + obs_radius_ax_scale], c = 'orange', lw=2, transform=ax_model.transAxes)
	
	ax_model.set_title('Model grism', fontsize=10)


	chi = (model_map-obs_map)/obs_error
	chi_icenter,chi_jcenter = np.unravel_index(np.argmax(obs_map), obs_map.shape)
	chi_central_region = chi[chi_icenter-10:chi_icenter+10,chi_jcenter-10:chi_jcenter+10]
	ax_residuals = fig.add_subplot(gs0[0,2])
	cp = ax_residuals.pcolormesh(X, Y, chi, shading='nearest', cmap = 'BuPu' , vmin = -5, vmax = 5)  # RdBu
	# ax_residuals.set_xlabel(r'wavelength $[\mu m]$', fontsize=5)
	# ax_residuals.set_ylabel(r'$\Delta$ DEC ["]', fontsize=5)
	# ax_residuals.tick_params(axis='both', which='major', labelsize=5)
	ax_residuals.axis('off')
	# cbar = fig.colorbar(cp, ax=ax_residuals)
	# cbar.ax.set_ylabel(r"$\chi$", fontsize=5)
	# cbar.ax.tick_params(labelsize=5)
	ax_residuals.plot([0.1, 0.1], [0.37, 0.63], 'k-', lw=2, transform=ax_residuals.transAxes)
	ax_residuals.text(0.2, 0.5, '0.5"', color = 'black', fontsize = 10, ha='center', va='center', rotation = 90, transform=ax_residuals.transAxes)

	ax_residuals.text(0.75, 0.5, r'$2r_{\text{e}}$', color = 'crimson', fontsize = 10, ha='center', va='center', transform=ax_residuals.transAxes)
	ax_residuals.plot([0.7, 0.7], [0.5 - re_ax_scale, 0.5 + re_ax_scale], c = 'crimson', lw=2, transform=ax_residuals.transAxes)

	ax_residuals.text(0.9, 0.5, r'$2r_{\text{obs}}$', color = 'orange', fontsize = 10, ha='center', va='center', transform=ax_residuals.transAxes)
	ax_residuals.plot([0.8, 0.8], [0.5 - obs_radius_ax_scale, 0.5 + obs_radius_ax_scale], c = 'orange', lw=2, transform=ax_residuals.transAxes)

	# ax_residuals.set_title(r'$\bar\chi_{center} = $' + str(round(np.sum(np.abs(chi_central_region))/(chi_central_region.shape[0]*chi_central_region.shape[1]),3)), fontsize=10)
	ax_residuals.set_title(r'Residual $\chi$ map', fontsize=10)

	x = np.linspace(0 - x0, direct_image_size - 1 - x0, direct_image_size)
	y = np.linspace(0 - y0, direct_image_size - 1 - y0, direct_image_size)
	X, Y = np.meshgrid(x, y)
	# X *= 0.0629/factor#put it in arcseconds
	# Y *= 0.0629/factor


	v0 = inf_data.posterior['v0'].quantile(0.5, dim=["chain", "draw"]).values
	x0_morph = inf_data.posterior['xc_morph'].quantile(0.5, dim=["chain", "draw"]).values
	y0_morph = inf_data.posterior['yc_morph'].quantile(0.5, dim=["chain", "draw"]).values
	x0_vel = inf_data.posterior['x0_vel'].quantile(0.5, dim=["chain", "draw"]).values
	y0_vel = inf_data.posterior['y0_vel'].quantile(0.5, dim=["chain", "draw"]).values

	#the center is the pixel whose value is closest to v0
	# center = [15,16] #np.unravel_index(np.nanargmin(np.abs(model_velocities - v0)), model_velocities.shape)
	velocites_center = model_velocities[int(x0_vel), int(y0_vel)]
	vel_map_ax = fig.add_subplot(gs0[1,0])
	cp = vel_map_ax.pcolormesh(X, Y,(model_velocities - v0), shading='nearest', cmap = 'RdBu_r')
	# plt.xlabel(r'$\Delta$ RA ["]',fontsize = 5)
	# plt.ylabel(r'$\Delta$ DEC ["]',fontsize = 5)
	vel_map_ax.axis('off')
	from mpl_toolkits.axes_grid1.inset_locator import inset_axes

	from matplotlib.patches import Ellipse

	# Define ellipse parameters
	center_x = (x0_morph-x0)  # Assuming the ellipse is centered at the median x position
	center_y = (y0_morph-y0) # If the galaxy is centered at y=0 in arcsec
	angle = -np.degrees(theta_Ha)  # Rotation angle in degrees

	# Skip r_obs ellipse for ideal mode tests (detected by "_ideal" in save_to_folder)
	is_ideal = save_to_folder is not None and '_ideal' in str(save_to_folder)

	if not is_ideal:
		width = 2*obs_radius  # Major axis (r_obs is the semi-major axis)
		height = 2 * (1 - ellip)*obs_radius  # Minor axis, where ellip is the ellipticity (ellip = 1 - b/a)

		# Create and add the r_obs ellipse
		ellipse_robs = Ellipse((center_x, center_y),width,height, angle=angle,
						edgecolor='orange', facecolor='none', linewidth=2, alpha = 0.5)
		ellipse_robs2 = Ellipse((center_x, center_y),width,height, angle=angle,
				 					edgecolor='orange', facecolor='none', linewidth=2, alpha = 0.5)
		ellipse_robs3 = Ellipse((center_x, center_y),width,height, angle=angle,
				 					edgecolor='orange', facecolor='none', linewidth=2, alpha = 0.5)

		vel_map_ax.add_patch(ellipse_robs)

	# Define ellipse parameters

	width = 2*re_50  # Major axis (r_obs is the semi-major axis)
	height = 2 * (1 - ellip)*re_50  # Minor axis, where ellip is the ellipticity (ellip = 1 - b/a)
	angle = -np.degrees(theta_Ha)  # Rotation angle in degrees

	# Create and add the ellipse
	ellipse_re = Ellipse((center_x, center_y),width,height, angle=angle,
					edgecolor='crimson', facecolor='none', linewidth=2, alpha = 0.5)
	ellipse_re2 = Ellipse((center_x, center_y),width,height, angle=angle,
					edgecolor='crimson', facecolor='none', linewidth=2, alpha = 0.5)
	ellipse_re3 = Ellipse((center_x, center_y),width,height, angle=angle,
					edgecolor='crimson', facecolor='none', linewidth=2, alpha = 0.5)

	vel_map_ax.add_patch(ellipse_re)



	# Define inset axes for the colorbar (position and size)
	cax = inset_axes(vel_map_ax, width="30%", height="5%", loc="lower right", borderpad=0.5)
	cbar = plt.colorbar(cp, cax = cax, orientation='horizontal')
	cbar.ax.tick_params(labelsize = 10)
	vel_map_ax.set_title(r'$v_{\text{obs}}$ map', fontsize=10)

	vel_map_ax.plot([0.1, 0.1], [0.37, 0.63], 'k-', lw=2, transform=vel_map_ax.transAxes)
	vel_map_ax.text(0.2, 0.5, '0.5"', color = 'black', fontsize = 10, ha='center', va='center', rotation = 90, transform=vel_map_ax.transAxes)

	# Add axis arrows using plot
	# vel_map_ax.plot([0.05, 0.15], [0.05, 0.05], '-', lw=2, transform=vel_map_ax.transAxes, clip_on=False, c = 'forestgreen')  # Horizontal arrow
	# vel_map_ax.plot([0.05, 0.05], [0.05, 0.15], '-', lw=2, transform=vel_map_ax.transAxes, clip_on=False, c = 'forestgreen')  # Vertical arrow

	# Add labels
	# vel_map_ax.text(0.2, 0.05, "Spatial", fontsize=10, color="forestgreen",
	# 			ha="left", va="center", transform=vel_map_ax.transAxes)

	# vel_map_ax.text(0.03, 0.3, "Spatial", fontsize=10, color="forestgreen",
	# 			ha="left", va="center", rotation=90, transform=vel_map_ax.transAxes)



	vel_map_ax.plot((x0_vel-x0), (y0_vel-y0), '+', markersize=10, label = 'velocity centroid', color = 'black') #*0.0629/factor
	vel_map_ax.plot((x0_morph-x0), (y0_morph-y0), '.', markersize=10, color = 'crimson')
	# vel_map_ax.legend(fontsize = 10, loc = 'lower right', borderaxespad = 2)

	veldisp_map_ax = fig.add_subplot(gs0[1,1])

	vel_max = np.nanmax(np.abs(model_velocities - v0))
	cmap_disp = matplotlib.colors.LinearSegmentedColormap.from_list(
	    'RdBu_r_pos', plt.cm.RdBu_r(np.linspace(0.5, 1.0, 128)))
	cp_disp = veldisp_map_ax.pcolormesh(X, Y, model_dispersions, shading='nearest',
	                                     cmap=cmap_disp, vmin=0, vmax=vel_max)
	# plt.xlabel(r'$\Delta$ RA ["]',fontsize = 5)
	# plt.ylabel(r'$\Delta$ DEC ["]',fontsize = 5)
	# veldisp_map_ax.tick_params(axis='both', which='major', labelsize=5)
	# cbar = plt.colorbar(cp, ax = veldisp_map_ax)
	# cbar.ax.set_ylabel(r'$\sigma_v$ [km/s]', fontsize = 5)
	veldisp_map_ax.axis('off')
	veldisp_map_ax.set_title(r'$\sigma_0$ map', fontsize=10)
	veldisp_map_ax.plot((x0_vel-x0), (y0_vel-y0), '+', markersize=10, label = 'velocity centroid', color = 'black')
	veldisp_map_ax.plot((x0_morph-x0), (y0_morph-y0), '.', markersize=10, color = 'crimson')
	veldisp_map_ax.legend(fontsize = 8, loc = 'lower right',borderaxespad = 2)

	veldisp_map_ax.plot([0.1, 0.1], [0.37, 0.63], 'k-', lw=2, transform=veldisp_map_ax.transAxes)
	veldisp_map_ax.text(0.2, 0.5, '0.5"', color = 'black', fontsize = 10, ha='center', va='center', rotation = 90, transform=veldisp_map_ax.transAxes)

	cax = inset_axes(veldisp_map_ax, width="30%", height="5%", loc="upper right", borderpad=0.5)
	cbar = plt.colorbar(cp_disp, cax=cax, orientation='horizontal')
	cbar.ax.tick_params(labelsize=10)

	veldisp_map_ax.add_patch(ellipse_re2)
	if not is_ideal:
		veldisp_map_ax.add_patch(ellipse_robs2)

	flux_map_ax = fig.add_subplot(gs0[1,2])

	cp = flux_map_ax.pcolormesh(X, Y,fluxes_mean, shading='nearest', cmap = 'BuPu')
	# plt.xlabel(r'$\Delta$ RA ["]',fontsize = 5)
	# plt.ylabel(r'$\Delta$ DEC ["]',fontsize = 5)
	flux_map_ax.axis('off')
	# cbar = plt.colorbar(cp, ax = flux_map_ax)
	# cbar.ax.set_ylabel('flux [Mjy?]', fontsize = 5)
	# cbar.ax.tick_params(labelsize = 5)
	_line_label = LINE_LABELS.get(line, line) if line else r'H$\alpha$'
	flux_map_ax.set_title(_line_label + ' map', fontsize=10)
	cax = inset_axes(flux_map_ax, width="30%", height="5%", loc="upper left", borderpad=0.5)
	cbar = plt.colorbar(cp, cax=cax, orientation='horizontal')
	cbar.ax.tick_params(labelsize=10)
	flux_map_ax.plot((x0_vel-x0), (y0_vel-y0), '+', markersize=10, color = 'black')
	flux_map_ax.plot((x0_morph-x0), (y0_morph-y0), '.', markersize=10, label = 'flux centroid', color = 'crimson')
	flux_map_ax.legend(fontsize = 8, loc = 'lower right',borderaxespad = 2)
	# flux_map_ax.legend(fontsize = 10, loc = 'lower right',borderaxespad = 2)

	flux_map_ax.plot([0.1, 0.1], [0.37, 0.63], 'k-', lw=2, transform=flux_map_ax.transAxes)
	flux_map_ax.text(0.2, 0.5, '0.5"', color = 'black', fontsize = 10, ha='center', va='center', rotation = 90, transform=flux_map_ax.transAxes)

	flux_map_ax.add_patch(ellipse_re3)
	if not is_ideal:
		flux_map_ax.add_patch(ellipse_robs3)


	# fig.suptitle('Object JADES ID: ' + str(save_to_folder), fontsize=15, fontweight='bold')
	# fig.savefig('FrescoHa/GoldSummaries/' + str(save_to_folder) + '.png', dpi=500)
	# plt.tight_layout()
	if save_to_folder != None:
		if name == 'summary':
			# Use ID for filename instead of extracting from folder name
			filename = str(ID) + '_summary.png' if ID is not None else str(save_to_folder).split('/')[0] + '_summary.png'
			fig.savefig(save_runs_path + save_to_folder + '/' + filename, dpi=300, bbox_inches="tight")
		else:
			fig.savefig('testing/' + save_to_folder + '/' + name + '_summary.png', dpi=500)
	plt.close()

	# Generate and save the big corner plot (prior + posterior overlay)
	if save_to_folder is not None and name == 'summary':
		v_sigma_16 = float(inf_data.posterior['v_sigma'].quantile(0.16, dim=["chain", "draw"], skipna=True).values)
		v_sigma_84 = float(inf_data.posterior['v_sigma'].quantile(0.84, dim=["chain", "draw"], skipna=True).values)
		v_sigma_50 = float(inf_data.posterior['v_sigma'].quantile(0.5,  dim=["chain", "draw"], skipna=True).values)
		sigma0_16  = float(inf_data.posterior['sigma0'].quantile(0.16,  dim=["chain", "draw"]).values)
		sigma0_84  = float(inf_data.posterior['sigma0'].quantile(0.84,  dim=["chain", "draw"]).values)
		sigma0_50  = float(inf_data.posterior['sigma0'].quantile(0.5,   dim=["chain", "draw"]).values)
		v_re_16    = float(inf_data.posterior['v_re'].quantile(0.16,    dim=["chain", "draw"]).values)
		v_re_84    = float(inf_data.posterior['v_re'].quantile(0.84,    dim=["chain", "draw"]).values)
		v_re_50    = float(inf_data.posterior['v_re'].quantile(0.5,     dim=["chain", "draw"]).values)

		if galaxy_model is not None:
			from .param_spec import all_param_specs
			_specs = [s for s in all_param_specs(
			              galaxy_model.morph_model,
			              galaxy_model.shared_kin_specs,
			              galaxy_model.rot_model)
			          if not s.fixed]
			_spec_map = {s.name: s for s in _specs}
			_var_names = [s.name for s in _specs if s.name in inf_data.posterior]
			_labels = [_spec_map[n].label for n in _var_names]
			_titles = [_spec_map[n].title for n in _var_names]
		else:
			_var_names = ['PA', 'i', 'Va', 'r_t', 'sigma0', 'PA_morph', 'amplitude', 'n', 'r_eff',
			              'xc_morph', 'yc_morph', 'x0_vel', 'y0_vel', 'v0']
			_labels = [r'PA [deg]', r'$i$ [deg]', r'$V_a$ [km/s]', r'$r_t$ [px]', r'$\sigma_0$ [km/s]',
			           r'PA$_{\rm morph}$ [deg]', r'$\text{amplitude}$', r'$n$', r'$r_{\text{e}}$ [px]',
			           r'$x_{0}$ [px]', r'$y_{0}$ [px]', r'$x_{0,v}$ [px]', r'$y_{0,v}$ [px]', r'$v_0$ [km/s]']
			_titles = [r'PA', r'$i$', r'$V_a$', r'$r_t$', r'$\sigma_0$', r'PA$_{\rm morph}$',
			           r'$\text{amplitude}$', r'$n$', r'$r_{\text{e}}$', r'$x_{0}$', r'$y_{0}$',
			           r'$x_{0, v}$', r'$y_{0,v}$', r'$v_0$']
		CORNER_KWARGS_PRIOR = dict(
			smooth=2, smooth1d=5,
			label_kwargs=dict(fontsize=20), title_kwargs=dict(fontsize=20),
			plot_density=False, plot_datapoints=True, fill_contours=True, plot_contours=True,
			show_titles=False, levels=[0.05, 0.16, 0.5, 0.68, 0.95], alpha=0.1, max_n_ticks=3)
		figure = corner.corner(inf_data, group='prior', var_names=_var_names,
		                       color='palevioletred', hist_bin_factor=4,
		                       weights=np.ones_like(inf_data.prior['sigma0'].values[0]) * 2,
		                       **CORNER_KWARGS_PRIOR)
		CORNER_KWARGS_POST = dict(
			smooth=2, smooth1d=5,
			label_kwargs=dict(fontsize=20), title_kwargs=dict(fontsize=20),
			quantiles=[0.16, 0.5, 0.84],
			plot_density=False, plot_datapoints=False, fill_contours=True, plot_contours=True,
			show_titles=True,
			labels=_labels,
			titles=_titles,
			max_n_ticks=3, divergences=False, linewidth=2, title_fmt='.1f')
		figure = corner.corner(inf_data, group='posterior', var_names=_var_names,
		                       truths=None, truth_color='blue', color='royalblue',
		                       fig=figure, hist_bin_factor=4, **CORNER_KWARGS_POST)
		_corner_filename = str(ID) + '_cornerplot.png' if ID is not None else save_to_folder + '_cornerplot.png'
		plt.savefig(save_runs_path + save_to_folder + '/' + _corner_filename, dpi=300)
		plt.close()

	return None, None

def plot_disk_summary_multi(observations, results, inf_data, wave_space, x0=31, y0=31, factor=2,
                            direct_image_size=62, save_to_folder=None, name=None, PA=None, i=None,
                            Va=None, r_t=None, sigma0=None, obs_radius=None, ellip=None,
                            theta_obs=None, theta_Ha=None, n=None, save_runs_path=None, ID=None,
                            galaxy_model=None, line=None):
	"""
	Create comprehensive summary plot for multi-observation disk model fitting results.

	Similar to plot_disk_summary but handles multiple observations. Creates a figure with:
	- N rows for N observations (each showing observed, model, and residual grism spectra)
	- 1 final row showing intrinsic velocity field, dispersion field, and flux map (shared)

	Parameters
	----------
	observations : list of GrismObservation
		List of GrismObservation objects that were fit
	results : dict
		Dictionary mapping observation names to their results, each containing:
		- 'observation': GrismObservation object
		- 'model_map': model grism spectrum
		- 'model_velocities_low': downsampled velocity field
		- 'model_dispersions_low': downsampled dispersion field
		- 'fluxes_mean': flux map
	inf_data : arviz.InferenceData
		MCMC inference results
	wave_space : numpy.ndarray
		Wavelength array
	x0, y0 : int, optional
		Center coordinates (default: 31)
	factor : int, optional
		Oversampling factor (default: 2)
	direct_image_size : int, optional
		Direct image size (default: 62)
	save_to_folder : str, optional
		Output folder path for saving figure
	name : str, optional
		Base filename for saving
	PA, i, Va, r_t, sigma0 : float, optional
		Best-fit kinematic parameters
	obs_radius, ellip : float, optional
		Morphological parameters
	theta_obs, theta_Ha : float, optional
		Position angles
	n : float, optional
		Sersic index
	save_runs_path : str, optional
		Base directory for saving
	ID : int, optional
		Source ID for output filenames

	Returns
	-------
	None

	Notes
	-----
	Saves figure as '{save_to_folder}_summary_multi.png' if save_to_folder is provided.
	Figure size scales with number of observations.
	"""
	from .grism import GrismObservation

	n_obs = len(observations)

	# Calculate figure size based on number of observations
	# Each observation row gets same height as original, intrinsic row gets same height
	row_height = 2.5  # Height per row in inches
	fig_height = row_height * (n_obs + 1)  # n_obs rows + 1 intrinsic row
	fig_width = 7

	fig = plt.figure(constrained_layout=True)
	fig.set_size_inches(fig_width, fig_height)

	# Create gridspec: n_obs + 1 rows, 3 columns
	height_ratios = [1] * (n_obs + 1)  # Equal height for all rows
	gs0 = fig.add_gridspec(n_obs + 1, 3, width_ratios=[4, 4, 4],
	                       height_ratios=height_ratios, hspace=0.05)

	# Get coordinate grids
	y = np.linspace(0 - y0, direct_image_size - 1 - y0, direct_image_size)
	x = np.linspace(0 - x0, direct_image_size - 1 - x0, direct_image_size)
	X_obs, Y_obs = np.meshgrid(x, y)

	X_intrinsic, Y_intrinsic = np.meshgrid(
		np.linspace(0 - x0, direct_image_size - 1 - x0, direct_image_size),
		np.linspace(0 - y0, direct_image_size - 1 - y0, direct_image_size)
	)

	# Extract shared parameters for intrinsic plots
	# v0 may be per-obs in multi-obs fits; fall back to first obs or 0
	first_obs_name_v0 = observations[0].name
	v0_key = f'v0_{first_obs_name_v0}'
	if v0_key in inf_data.posterior:
		v0 = inf_data.posterior[v0_key].quantile(0.5, dim=["chain", "draw"]).values
	elif 'v0' in inf_data.posterior:
		v0 = inf_data.posterior['v0'].quantile(0.5, dim=["chain", "draw"]).values
	else:
		v0 = 0.0
	x0_morph = inf_data.posterior['xc_morph'].quantile(0.5, dim=["chain", "draw"]).values
	y0_morph = inf_data.posterior['yc_morph'].quantile(0.5, dim=["chain", "draw"]).values
	x0_vel = inf_data.posterior['x0_vel'].quantile(0.5, dim=["chain", "draw"]).values
	y0_vel = inf_data.posterior['y0_vel'].quantile(0.5, dim=["chain", "draw"]).values

	re_50 = float(inf_data.posterior['r_eff'].quantile(0.5, dim=["chain", "draw"]).values)
	re_50_minor = re_50 * (1 - ellip)
	re_50_proj = np.maximum(re_50 * np.abs(np.cos(np.pi/2 - theta_Ha)), re_50_minor)

	# Plot each observation in its own row
	for obs_idx, obs in enumerate(observations):
		obs_name = obs.name
		obs_results = results[obs_name]
		obs_map = obs.obs_map
		obs_error = obs.obs_error
		model_map = obs_results['model_map']

		# Adjust coordinates for this observation's shape
		y_obs = np.linspace(0 - y0, obs_map.shape[0] - 1 - y0, obs_map.shape[0])
		x_obs = np.linspace(0 - x0, obs_map.shape[1] - 1 - x0, obs_map.shape[1])
		X_this, Y_this = np.meshgrid(x_obs, y_obs)

		# Try to compute obs_radius for this observation
		try:
			im_conv, segment_map, rmax, rmax_proj = make_mask(obs_map, 5, save_to_folder)
			obs_radius_this = rmax
			obs_radius_proj_this = rmax_proj
		except:
			try:
				im_conv, segment_map, rmax, rmax_proj = make_mask(obs_map, 3, save_to_folder)
				obs_radius_this = rmax
				obs_radius_proj_this = rmax_proj
			except:
				obs_radius_this = 0.0
				obs_radius_proj_this = 0.0

		obs_radius_ax_scale = obs_radius_proj_this / obs_map.shape[0] if obs_map.shape[0] > 0 else 0
		re_ax_scale = re_50_proj / obs_map.shape[0] if obs_map.shape[0] > 0 else 0

		# Panel 1: Observed grism
		ax_obs = fig.add_subplot(gs0[obs_idx, 0])
		cp = ax_obs.pcolormesh(X_this, Y_this, obs_map, shading='nearest', cmap='BuPu',
		                       vmax=obs_map.max(), vmin=obs_map.min())
		ax_obs.axis('off')

		# Add scale bar
		ax_obs.plot([0.1, 0.1], [0.37, 0.63], 'k-', lw=2, transform=ax_obs.transAxes)
		ax_obs.text(0.18, 0.5, '0.5"', color='black', fontsize=10, ha='center',
		           va='center', rotation=90, transform=ax_obs.transAxes)

		# Add axis labels for first row
		if obs_idx == 0:
			ax_obs.plot([0.05, 0.15], [0.05, 0.05], '-', lw=2, transform=ax_obs.transAxes,
			           clip_on=False, c='mediumblue')
			ax_obs.plot([0.05, 0.05], [0.05, 0.15], '-', lw=2, transform=ax_obs.transAxes,
			           clip_on=False, c='forestgreen')
			ax_obs.text(0.2, 0.05, "Dispersion", fontsize=10, color="mediumblue",
			           ha="left", va="center", transform=ax_obs.transAxes)
			ax_obs.text(0.03, 0.3, "Spatial", fontsize=10, color="forestgreen",
			           ha="left", va="center", rotation=90, transform=ax_obs.transAxes)

		# Add radius markers
		ax_obs.text(0.75, 0.5, r'$2r_{\text{e}}$', color='crimson', fontsize=10,
		           ha='center', va='center', transform=ax_obs.transAxes)
		ax_obs.plot([0.7, 0.7], [0.5 - re_ax_scale, 0.5 + re_ax_scale], c='crimson',
		           lw=2, transform=ax_obs.transAxes)

		ax_obs.text(0.9, 0.5, r'$2r_{\text{obs}}$', color='orange', fontsize=10,
		           ha='center', va='center', transform=ax_obs.transAxes)
		ax_obs.plot([0.8, 0.8], [0.5 - obs_radius_ax_scale, 0.5 + obs_radius_ax_scale],
		           c='orange', lw=2, transform=ax_obs.transAxes)

		ax_obs.set_title(f'Observed grism ({obs_name})', fontsize=10)

		# Panel 2: Model grism
		ax_model = fig.add_subplot(gs0[obs_idx, 1])
		cp = ax_model.pcolormesh(X_this, Y_this, model_map, shading='nearest', cmap='BuPu',
		                         vmax=obs_map.max(), vmin=obs_map.min())
		ax_model.axis('off')

		ax_model.plot([0.1, 0.1], [0.37, 0.63], 'k-', lw=2, transform=ax_model.transAxes)
		ax_model.text(0.18, 0.5, '0.5"', color='black', fontsize=10, ha='center',
		             va='center', rotation=90, transform=ax_model.transAxes)

		ax_model.text(0.75, 0.5, r'$2r_{\text{e}}$', color='crimson', fontsize=10,
		             ha='center', va='center', transform=ax_model.transAxes)
		ax_model.plot([0.7, 0.7], [0.5 - re_ax_scale, 0.5 + re_ax_scale], c='crimson',
		             lw=2, transform=ax_model.transAxes)

		ax_model.text(0.9, 0.5, r'$2r_{\text{obs}}$', color='orange', fontsize=10,
		             ha='center', va='center', transform=ax_model.transAxes)
		ax_model.plot([0.8, 0.8], [0.5 - obs_radius_ax_scale, 0.5 + obs_radius_ax_scale],
		             c='orange', lw=2, transform=ax_model.transAxes)

		ax_model.set_title(f'Model grism ({obs_name})', fontsize=10)

		# Panel 3: Residuals
		chi = (model_map - obs_map) / obs_error
		ax_residuals = fig.add_subplot(gs0[obs_idx, 2])
		cp = ax_residuals.pcolormesh(X_this, Y_this, chi, shading='nearest', cmap='BuPu',
		                             vmin=-5, vmax=5)
		ax_residuals.axis('off')

		ax_residuals.plot([0.1, 0.1], [0.37, 0.63], 'k-', lw=2, transform=ax_residuals.transAxes)
		ax_residuals.text(0.2, 0.5, '0.5"', color='black', fontsize=10, ha='center',
		                 va='center', rotation=90, transform=ax_residuals.transAxes)

		ax_residuals.text(0.75, 0.5, r'$2r_{\text{e}}$', color='crimson', fontsize=10,
		                 ha='center', va='center', transform=ax_residuals.transAxes)
		ax_residuals.plot([0.7, 0.7], [0.5 - re_ax_scale, 0.5 + re_ax_scale], c='crimson',
		                 lw=2, transform=ax_residuals.transAxes)

		ax_residuals.text(0.9, 0.5, r'$2r_{\text{obs}}$', color='orange', fontsize=10,
		                 ha='center', va='center', transform=ax_residuals.transAxes)
		ax_residuals.plot([0.8, 0.8], [0.5 - obs_radius_ax_scale, 0.5 + obs_radius_ax_scale],
		                 c='orange', lw=2, transform=ax_residuals.transAxes)

		ax_residuals.set_title(r'Residual $\chi$ map', fontsize=10)

	# Last row: Intrinsic velocity, dispersion, and flux maps (shared across observations).
	# Genuinely unrotated -- same (PySersic/sky) frame as the xc_morph/yc_morph markers
	# plotted below -- NOT observation 0's own rotated rendering.
	first_obs_name = observations[0].name
	intrinsic = results.get('intrinsic', results[first_obs_name])
	model_velocities = intrinsic['model_velocities_low']
	model_dispersions = intrinsic['model_dispersions_low']
	fluxes_mean = intrinsic['fluxes_mean']

	velocites_center = model_velocities[int(x0_vel), int(y0_vel)] if model_velocities.shape[0] > int(x0_vel) and model_velocities.shape[1] > int(y0_vel) else 0

	# Ellipse parameters for intrinsic plots
	from matplotlib.patches import Ellipse

	# Skip r_obs ellipse for ideal mode tests (detected by "_ideal" in save_to_folder)
	is_ideal = save_to_folder is not None and '_ideal' in str(save_to_folder)

	center_x = (x0_morph - x0)
	center_y = (y0_morph - y0)
	width_obs = 2 * obs_radius if obs_radius is not None else 0
	height_obs = 2 * (1 - ellip) * obs_radius if obs_radius is not None else 0
	width_re = 2 * re_50
	height_re = 2 * (1 - ellip) * re_50
	angle = -np.degrees(theta_Ha)

	# Panel 1: Velocity map
	# No v0 subtraction here -- the intrinsic field never had a v0 offset added
	# (v0 is a per-observation wavelength-calibration term, not intrinsic to the galaxy).
	vel_map_ax = fig.add_subplot(gs0[n_obs, 0])
	cp = vel_map_ax.pcolormesh(X_intrinsic, Y_intrinsic, model_velocities,
	                           shading='nearest', cmap='RdBu_r')
	vel_map_ax.axis('off')

	# Add ellipses (skip r_obs for ideal mode)
	if not is_ideal and obs_radius is not None and obs_radius > 0:
		ellipse_robs = Ellipse((center_x, center_y), width_obs, height_obs, angle=angle,
		                       edgecolor='orange', facecolor='none', linewidth=2, alpha=0.5)
		vel_map_ax.add_patch(ellipse_robs)

	ellipse_re = Ellipse((center_x, center_y), width_re, height_re, angle=angle,
	                     edgecolor='crimson', facecolor='none', linewidth=2, alpha=0.5)
	vel_map_ax.add_patch(ellipse_re)

	from mpl_toolkits.axes_grid1.inset_locator import inset_axes
	cax = inset_axes(vel_map_ax, width="30%", height="5%", loc="lower right", borderpad=0.5)
	cbar = plt.colorbar(cp, cax=cax, orientation='horizontal')
	cbar.ax.tick_params(labelsize=10)
	vel_map_ax.set_title(r'$v_{\text{obs}}$ map', fontsize=10)

	vel_map_ax.plot([0.1, 0.1], [0.37, 0.63], 'k-', lw=2, transform=vel_map_ax.transAxes)
	vel_map_ax.text(0.2, 0.5, '0.5"', color='black', fontsize=10, ha='center',
	               va='center', rotation=90, transform=vel_map_ax.transAxes)

	vel_map_ax.plot((x0_vel - x0), (y0_vel - y0), '+', markersize=10, color='black')
	vel_map_ax.plot((x0_morph - x0), (y0_morph - y0), '.', markersize=10, color='crimson')

	# Panel 2: Dispersion map
	veldisp_map_ax = fig.add_subplot(gs0[n_obs, 1])
	vel_max = np.nanmax(np.abs(model_velocities))
	cmap_disp = matplotlib.colors.LinearSegmentedColormap.from_list(
	    'RdBu_r_pos', plt.cm.RdBu_r(np.linspace(0.5, 1.0, 128)))
	veldisp_map_ax.pcolormesh(X_intrinsic, Y_intrinsic, model_dispersions, shading='nearest',
	                          cmap=cmap_disp, vmin=0, vmax=vel_max)
	veldisp_map_ax.axis('off')
	veldisp_map_ax.set_title(r'$\sigma_0$ map', fontsize=10)

	veldisp_map_ax.plot((x0_vel - x0), (y0_vel - y0), '+', markersize=10, label='velocity centroid', color='black')
	veldisp_map_ax.plot((x0_morph - x0), (y0_morph - y0), '.', markersize=10, label='flux centroid', color='crimson')
	veldisp_map_ax.legend(fontsize=8, loc='lower right', borderaxespad=2)

	veldisp_map_ax.plot([0.1, 0.1], [0.37, 0.63], 'k-', lw=2, transform=veldisp_map_ax.transAxes)
	veldisp_map_ax.text(0.2, 0.5, '0.5"', color='black', fontsize=10, ha='center',
	                   va='center', rotation=90, transform=veldisp_map_ax.transAxes)

	cax = inset_axes(veldisp_map_ax, width="30%", height="5%", loc="upper right", borderpad=0.5)
	cbar = plt.colorbar(cp, cax=cax, orientation='horizontal')
	cbar.ax.tick_params(labelsize=10)

	if not is_ideal and obs_radius is not None and obs_radius > 0:
		ellipse_robs2 = Ellipse((center_x, center_y), width_obs, height_obs, angle=angle,
		                        edgecolor='orange', facecolor='none', linewidth=2, alpha=0.5)
		veldisp_map_ax.add_patch(ellipse_robs2)

	ellipse_re2 = Ellipse((center_x, center_y), width_re, height_re, angle=angle,
	                      edgecolor='crimson', facecolor='none', linewidth=2, alpha=0.5)
	veldisp_map_ax.add_patch(ellipse_re2)

	# Panel 3: Flux map
	flux_map_ax = fig.add_subplot(gs0[n_obs, 2])
	cp = flux_map_ax.pcolormesh(X_intrinsic, Y_intrinsic, fluxes_mean, shading='nearest', cmap='BuPu')
	flux_map_ax.axis('off')
	_line_label = LINE_LABELS.get(line, line) if line else r'H$\alpha$'
	flux_map_ax.set_title(_line_label + ' map', fontsize=10)
	cax = inset_axes(flux_map_ax, width="30%", height="5%", loc="upper left", borderpad=0.5)
	cbar = plt.colorbar(cp, cax=cax, orientation='horizontal')
	cbar.ax.tick_params(labelsize=10)

	flux_map_ax.plot((x0_vel - x0), (y0_vel - y0), '+', markersize=10, label='velocity centroid', color='black')
	flux_map_ax.plot((x0_morph - x0), (y0_morph - y0), '.', markersize=10, label='flux centroid', color='crimson')
	flux_map_ax.legend(fontsize=8, loc='lower right', borderaxespad=2)

	flux_map_ax.plot([0.1, 0.1], [0.37, 0.63], 'k-', lw=2, transform=flux_map_ax.transAxes)
	flux_map_ax.text(0.2, 0.5, '0.5"', color='black', fontsize=10, ha='center',
	                va='center', rotation=90, transform=flux_map_ax.transAxes)

	if not is_ideal and obs_radius is not None and obs_radius > 0:
		ellipse_robs3 = Ellipse((center_x, center_y), width_obs, height_obs, angle=angle,
		                        edgecolor='orange', facecolor='none', linewidth=2, alpha=0.5)
		flux_map_ax.add_patch(ellipse_robs3)

	ellipse_re3 = Ellipse((center_x, center_y), width_re, height_re, angle=angle,
	                      edgecolor='crimson', facecolor='none', linewidth=2, alpha=0.5)
	flux_map_ax.add_patch(ellipse_re3)

	# Save figure
	if save_to_folder is not None:
		if name == 'summary':
			filename = str(ID) + '_summary_multi.png' if ID is not None else str(save_to_folder).split('/')[0] + '_summary_multi.png'
			fig.savefig(save_runs_path + save_to_folder + '/' + filename, dpi=300, bbox_inches="tight")
		else:
			fig.savefig('testing/' + save_to_folder + '/' + name + '_summary_multi.png', dpi=500)
	plt.close()


	# gs1 = gs0[2,:]

	fig, corner_ax = plt.subplots(figsize=(6, 5))
	# corner_ax = fig.add_subplot(gs1)

 #, 'fluxes_scaling': None}
	
	v_sigma_16 = float(inf_data.posterior['v_sigma'].quantile(0.16, dim=["chain", "draw"], skipna=True).values)
	v_sigma_84 = float(inf_data.posterior['v_sigma'].quantile(0.84, dim=["chain", "draw"], skipna=True).values)
	v_sigma_50 = float(inf_data.posterior['v_sigma'].quantile(0.5, dim=["chain", "draw"], skipna=True).values)

	sigma0_16 = float(inf_data.posterior['sigma0'].quantile(0.16, dim=["chain", "draw"]).values)
	sigma0_84 = float(inf_data.posterior['sigma0'].quantile(0.84, dim=["chain", "draw"]).values)
	
	sigma0_50 = float(inf_data.posterior['sigma0'].quantile(0.5, dim=["chain", "draw"]).values)

	v_re_50 = float(inf_data.posterior['v_re'].quantile(0.5, dim=["chain", "draw"]).values)
	v_re_16 = float(inf_data.posterior['v_re'].quantile(0.16, dim=["chain", "draw"]).values)
	v_re_84 = float(inf_data.posterior['v_re'].quantile(0.84, dim=["chain", "draw"]).values)
	
	v_sigma_min = 0.5*v_sigma_16
	v_sigma_max = 1.5*v_sigma_84
		
	sigma0_min = 0.5*sigma0_16
	sigma0_max = 1.5*sigma0_84

	# range = [(None,None), (None,None), (None,None), (None,None), (sigma0_min,sigma0_max), (None,None), (None,None), (None,None), (v_sigma_min,v_sigma_max), (None,None)]
	CORNER_KWARGS = dict(
		smooth=2,
		smooth1d = 5,
		label_kwargs=dict(fontsize=20),
		title_kwargs=dict(fontsize=20),
		plot_density=False,
		plot_datapoints=True,
		fill_contours=True,
		plot_contours=True,
		# labels=[r'PA [deg]', r'$i$ [deg]', r'$V_a$ [km/s]', r'$r_t$ [px]', r'$\sigma_0$ [km/s]',r'n', r'$r_e$ [px]', r'$v(r_e)$ [km/s]' ], # r'$x_{0}$ [px]', r'$y_{0}$ [px]'],
		show_titles=False,
		levels = [0.05,0.16,0.5,0.68, 0.95],
		alpha = 0.1,
		max_n_ticks=3)
	bin_factor = [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2]
	# Build var_names: use galaxy_model specs when available, else fall back to hardcoded defaults
	if galaxy_model is not None:
		from .param_spec import all_param_specs
		_base_specs = [s for s in all_param_specs(
		                   galaxy_model.morph_model,
		                   galaxy_model.shared_kin_specs,
		                   galaxy_model.rot_model)
		               if not s.fixed and s.name not in ('amplitude', 'v0')]
		_spec_map = {s.name: s for s in _base_specs}
		_corner_base = [s.name for s in _base_specs if s.name in inf_data.posterior]
		_corner_labels_base = [_spec_map[n].label for n in _corner_base]
		_corner_titles_base = [_spec_map[n].title for n in _corner_base]
		# morphology summaries recorded as deterministic sites (e.g. PixelMorphology)
		for _n in getattr(galaxy_model.morph_model, 'derived_names', []):
			if _n in inf_data.posterior and _n in inf_data.prior and _n not in _corner_base:
				_corner_base.append(_n)
				_corner_labels_base.append(_DERIVED_MORPH_LABELS.get(_n, _n))
				_corner_titles_base.append(_DERIVED_MORPH_LABELS.get(_n, _n))
	else:
		_corner_base = ['PA', 'i', 'Va', 'r_t', 'sigma0', 'PA_morph', 'n', 'r_eff',
		                'xc_morph', 'yc_morph', 'x0_vel', 'y0_vel']
		_corner_labels_base = [r'PA [deg]', r'$i$ [deg]', r'$V_a$ [km/s]', r'$r_t$ [px]',
		                       r'$\sigma_0$ [km/s]', r'PA$_{\rm morph}$ [deg]', r'$n$', r'$r_{\text{e}}$ [px]',
		                       r'$x_{0}$ [px]', r'$y_{0}$ [px]', r'$x_{0,v}$ [px]', r'$y_{0,v}$ [px]']
		_corner_titles_base = [r'PA', r'$i$', r'$V_a$', r'$r_t$', r'$\sigma_0$', r'PA$_{\rm morph}$',
		                       r'$n$', r'$r_{\text{e}}$', r'$x_{0}$', r'$y_{0}$', r'$x_{0, v}$', r'$y_{0,v}$']
	if 'amplitude' in inf_data.posterior:
		_corner_base.append('amplitude')
		_corner_labels_base.append(r'$\text{amplitude}$')
		_corner_titles_base.append(r'$\text{amplitude}$')
	else:
		for _k in inf_data.posterior:
			if str(_k).startswith('amplitude_'):
				_corner_base.append(str(_k))
				_corner_labels_base.append(r'amp$_{\rm ' + str(_k)[len('amplitude_'):] + r'}$')
				_corner_titles_base.append(r'amp$_{\rm ' + str(_k)[len('amplitude_'):] + r'}$')
	if 'v0' in inf_data.posterior:
		_corner_base.append('v0')
		_corner_labels_base.append(r'$v_0$ [km/s]')
		_corner_titles_base.append(r'$v_0$')
	else:
		for _k in inf_data.posterior:
			if str(_k).startswith('v0_'):
				_corner_base.append(str(_k))
				_corner_labels_base.append(r'$v_{0,' + str(_k)[len('v0_'):] + r'}$ [km/s]')
				_corner_titles_base.append(r'$v_{0,' + str(_k)[len('v0_'):] + r'}$')

	figure = corner.corner(inf_data, group='prior', var_names=_corner_base,
						color='palevioletred', hist_bin_factor = 4, weights = np.ones_like(inf_data.prior['sigma0'].values[0])*2, **CORNER_KWARGS)
	CORNER_KWARGS = dict(
		smooth=2,
		smooth1d=5,
		label_kwargs=dict(fontsize=20),
		title_kwargs=dict(fontsize=20),
		quantiles=[0.16, 0.5, 0.84],
		plot_density=False,
		plot_datapoints=False,
		fill_contours=True,
		plot_contours=True,
		show_titles=True,
		labels=_corner_labels_base,
		titles=_corner_titles_base,
		max_n_ticks=3,
		divergences=False,
		linewidth=2,
		title_fmt = '.1f')
	# truths = { 'PA': PA, 'i': i, 'Va': Va,
	# 					  'r_t': r_t, 'sigma0': sigma0}
	# corner_range = [0.999, 0.999,[-600,0], [0,10], [60,170], 0.999, 0.999, 0.999,[1,6], 0.999, [14,15.5]]
	figure = corner.corner(inf_data, group='posterior', var_names=_corner_base, truths=None, truth_color='blue',
						color='royalblue', fig = figure, hist_bin_factor = 4, **CORNER_KWARGS) #range = corner_range,

	
	#overplot a posteriors colored in green for the last six paramters
	# corner.overplot(figure, inf_data, group='posterior', var_names=['r_eff', 'xc_morph', 'yc_morph', 'PA_morph', 'amplitude', 'n'], color = 'green', range = corner_range, **CORNER_KWARGS)
	#set the axis ratio
	# plt.gca().set(box_aspect=1)
	if save_to_folder != None:
		if name == 'summary':
			# Use ID for filename instead of folder name
			filename = str(ID) + '_cornerplot.png' if ID is not None else save_to_folder + '_cornerplot.png'
			plt.savefig(save_runs_path + save_to_folder + '/' + filename, dpi=300)
			plt.close()
			figure_image = plt.imread(save_runs_path + save_to_folder + '/' + filename)
		elif name == 'pretty':
			plt.savefig('FrescoHa/PrettySummaries/' + save_to_folder + '_corner.png', dpi=500)
			plt.close()
			figure_image = plt.imread('FrescoHa/PrettySummaries/' + save_to_folder + '_corner.png')
		else:
			plt.savefig('testing/' + save_to_folder + '/' + name + '_corner.png', dpi=500)
			plt.close()
			figure_image = plt.imread('testing/' + save_to_folder + '/' + name + '_corner.png')
	corner_ax.imshow(figure_image, origin = 'upper')
	corner_ax.axis('off')
	corner_ax.text(0.6,0.8, r'$\sigma_0 = $' + str(round(sigma0_50,1)) + r'$^{+' + str(round(sigma0_84- sigma0_50, 1)) + r'}' +  r'_{-' + str(round(sigma0_50- sigma0_16, 1)) + r'}$' + r' km/s', transform=corner_ax.transAxes, fontsize=10, va='top', color='black')
	corner_ax.text(0.6,0.75, r'$v_{re} = $' + str(round(v_re_50,1)) +  r'$^{+' + str(round(v_re_84 - v_re_50,1)) + r'}' +  r'_{-' + str(round(v_re_50 - v_re_16,1)) + r'}$' + r' km/s', transform=corner_ax.transAxes, fontsize=10, va='top', color='black')
	corner_ax.text(0.6,0.7, r'$v/\sigma_0 = $' + str(round(v_sigma_50,1)) +  r'$^{+' + str(round(v_sigma_84 - v_sigma_50,1)) + r'}' +  r'_{-' + str(round(v_sigma_50 - v_sigma_16,1)) + r'}$', transform=corner_ax.transAxes, fontsize=10, va='top', color='black')
# + r'$^{+' + str(round(v_re_84 - v_re_50,2)) + r'$}_{-$' + str(round(v_re_50 - v_re_16,2)) + r'} km/s'
	# corner_ax.set_title('Kinematic posteriors', fontsize=8)

	corner_ax.title.set_position([.5, 0.9])
	# Use ID for title if available
	title_id = str(ID) if ID is not None else str(save_to_folder)
	fig.suptitle('Object JADES ID: ' + title_id, fontsize=10, fontweight='bold')

	if save_to_folder != None:
		if name == 'summary':
				# Use ID for filename instead of folder name
				filename = str(ID) + '_summary_corner.png' if ID is not None else save_to_folder + '_summary_corner.png'
				fig.savefig(save_runs_path + save_to_folder + '/' + filename, dpi=300)
		elif name == 'pretty':
			fig.savefig('FrescoHa/PrettySummaries/' + save_to_folder + '_corner.png', dpi=500)
		else:
			fig.savefig('testing/' + save_to_folder + '/' + name + '_corner.png', dpi=500)
		# fig.savefig('summary_plots/CONGRESS/' + save_to_folder.split('/')[0] + '_' + name + '.png', dpi=500)
	else:
		raise ValueError('Please provide a folder to save the corner plot')
	# plt.show()
	# fig.savefig('fitting_results/' + str(save_to_folder) + '/cornerplot_text' + '.png', dpi=300)
	plt.close()

	return None,None


_DERIVED_MORPH_LABELS = {
	'r_eff': r'$r_{\rm e}$ [px]', 'r_90': r'$r_{90}$ [px]', 'xc_morph': r'$x_0$ [px]',
	'yc_morph': r'$y_0$ [px]', 'PA_morph': r'PA$_{\rm morph}$ [deg]',
}


def plot_pixel_morph(inf_data, morph_model, out_dir, ID):
	"""Outputs of a PixelMorphology fit: FITS cube and summary figure of the intrinsic
	map (normalised, map frame) -- posterior 16/50/84%, the log-correction delta, the
	template and the support."""
	from astropy.io import fits as _fits

	ld = inf_data.posterior['log_delta']
	draws = ld.stack(sample=('chain', 'draw')).transpose('sample', ...).values
	lg = inf_data.posterior['log_gamma'].values.ravel() if 'log_gamma' in inf_data.posterior else np.zeros(len(draws))
	step = max(1, len(draws) // 500)
	maps = np.stack([np.asarray(morph_model.normalized_map(d, g)) for d, g in zip(draws[::step], lg[::step])])
	m16, m50, m84 = np.percentile(maps, [16, 50, 84], axis=0)
	d50 = np.median(draws, axis=0)
	T = np.where(morph_model.support, morph_model.template, 0.0)
	T = T / T.sum()
	snr = np.where(m84 > m16, m50 / np.maximum((m84 - m16) / 2, 1e-30), 0.0)

	hdr = _fits.Header()
	hdr['THETAMAP'] = (morph_model.theta_map, 'map frame rotation from north-up ref frame [deg]')
	hdr['SIGDELTA'] = morph_model.sigma_delta
	hdr['CORRLEN'] = morph_model.corr_len
	hdr['FLOOR'] = morph_model.floor
	hdul = _fits.HDUList([_fits.PrimaryHDU(header=hdr),
	                      _fits.ImageHDU(m50, name='MAP_50'), _fits.ImageHDU(m16, name='MAP_16'),
	                      _fits.ImageHDU(m84, name='MAP_84'), _fits.ImageHDU(d50, name='LOGDELTA_50'),
	                      _fits.ImageHDU(T, name='TEMPLATE'),
	                      _fits.ImageHDU(morph_model.support.astype(np.int16), name='SUPPORT')])
	hdul.writeto(f'{out_dir}{ID}_pixel_morph.fits', overwrite=True)

	fig, axes = plt.subplots(1, 5, figsize=(20, 4.4))
	vmax = max(T.max(), m50.max())
	panels = [(T, 'template (normalised)', 'BuPu', 0, vmax),
	          (m50, 'intrinsic map (median)', 'BuPu', 0, vmax),
	          (m50 - T, 'map $-$ template', 'RdBu_r', -np.abs(m50 - T).max(), np.abs(m50 - T).max()),
	          (np.where(morph_model.support, d50, np.nan), r'median $\delta$', 'RdBu_r', -2, 2),
	          (snr, 'map S/N', 'viridis', 0, None)]
	for ax, (img, title, cmap, vmin, vmx) in zip(axes, panels):
		im = ax.imshow(img, origin='lower', cmap=cmap, vmin=vmin, vmax=vmx)
		ax.contour(morph_model.support, levels=[0.5], colors='k', linewidths=0.6)
		ax.set_title(title, fontsize=12)
		ax.set_xticks([]); ax.set_yticks([])
		plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
	fig.suptitle(f'ID {ID}: pixel morphology (map frame, theta = {morph_model.theta_map:.1f} deg)')
	plt.savefig(f'{out_dir}{ID}_pixel_morph.png', dpi=200, bbox_inches='tight')
	plt.close(fig)


def plot_multi_obs_comparison_cornerplot(inf_data_list, run_labels, colors, save_path, ID=None):
	"""
	Overlay posteriors from multiple runs (e.g. R, C, joint) on a single corner plot.

	Parameters
	----------
	inf_data_list : list of arviz.InferenceData
		One entry per run, in the order they should be plotted.
	run_labels : list of str
		Display name for each run (e.g. ['R', 'C', 'Joint']).
	colors : list of str
		Matplotlib color for each run.
	save_path : str
		Full path (including filename) where the PNG is saved.
	ID : int or None
		Source ID used in the figure title.
	"""
	# Shared physical params present in all runs (individual and joint)
	shared_var_names = ['PA', 'i', 'Va', 'r_t', 'sigma0', 'PA_morph', 'n', 'r_eff',
	                    'xc_morph', 'yc_morph', 'x0_vel', 'y0_vel']
	shared_labels = [r'PA [deg]', r'$i$ [deg]', r'$V_a$ [km/s]', r'$r_t$ [px]', r'$\sigma_0$ [km/s]',
	                 r'PA$_{\rm morph}$ [deg]', r'$n$', r'$r_{\rm e}$ [px]',
	                 r'$x_{0}$ [px]', r'$y_{0}$ [px]', r'$x_{0,v}$ [px]', r'$y_{0,v}$ [px]']

	# Add amplitude/v0 only if they exist in all runs (single-obs fits still use shared params)
	if all('amplitude' in idf.posterior for idf in inf_data_list):
		shared_var_names.append('amplitude')
		shared_labels.append(r'amplitude')
	if all('v0' in idf.posterior for idf in inf_data_list):
		shared_var_names.append('v0')
		shared_labels.append(r'$v_0$ [km/s]')

	CORNER_KWARGS = dict(
		smooth=2, smooth1d=5,
		label_kwargs=dict(fontsize=14), title_kwargs=dict(fontsize=14),
		quantiles=[0.16, 0.5, 0.84],
		plot_density=False, plot_datapoints=False,
		fill_contours=True, plot_contours=True,
		show_titles=False, levels=[0.16, 0.5, 0.68, 0.95],
		max_n_ticks=3, divergences=False, linewidth=1.5, title_fmt='.1f')

	figure = None
	for inf_data, color in zip(inf_data_list, colors):
		figure = corner.corner(
			inf_data, group='posterior', var_names=shared_var_names,
			labels=shared_labels if figure is None else None,
			color=color, fig=figure, hist_bin_factor=4, **CORNER_KWARGS)

	# Add legend
	legend_handles = [plt.Line2D([0], [0], color=c, linewidth=2, label=l)
	                  for c, l in zip(colors, run_labels)]
	figure.legend(handles=legend_handles, fontsize=14, loc='upper right',
	              bbox_to_anchor=(0.98, 0.98), frameon=True)

	title = f'Object ID: {ID}' if ID is not None else 'Comparison cornerplot'
	figure.suptitle(title, fontsize=14, fontweight='bold')

	plt.savefig(save_path, dpi=200, bbox_inches='tight')
	plt.close()

	# Separate figure: per-obs v0 and amplitude comparison
	# Collect per-obs keys from joint fit (last in list) and individual fits
	joint_inf = inf_data_list[-1]
	per_obs_v0_keys = [k for k in joint_inf.posterior if k.startswith('v0_')]
	per_obs_amp_keys = [k for k in joint_inf.posterior if k.startswith('amplitude_')]

	if per_obs_v0_keys or per_obs_amp_keys:
		n_cols = len(per_obs_v0_keys) + len(per_obs_amp_keys)
		fig_perobs, axes_perobs = plt.subplots(1, n_cols, figsize=(4 * n_cols, 4))
		if n_cols == 1:
			axes_perobs = [axes_perobs]

		ax_idx = 0
		for v0_key in sorted(per_obs_v0_keys):
			obs_name = v0_key[len('v0_'):]
			ax = axes_perobs[ax_idx]
			# Joint fit per-obs v0
			samples_joint = joint_inf.posterior[v0_key].values.flatten()
			ax.hist(samples_joint, bins=40, color=colors[-1], alpha=0.5, density=True,
			        label=f'Joint {obs_name}')
			# Individual fit v0 if available (match obs_name to run label)
			for ind_inf, ind_label, ind_color in zip(inf_data_list[:-1], run_labels[:-1], colors[:-1]):
				if ind_label == obs_name and 'v0' in ind_inf.posterior:
					samples_ind = ind_inf.posterior['v0'].values.flatten()
					ax.hist(samples_ind, bins=40, color=ind_color, alpha=0.5, density=True,
					        label=ind_label)
			ax.set_xlabel(r'$v_0$ [km/s]', fontsize=12)
			ax.set_title(obs_name, fontsize=12)
			ax.legend(fontsize=10)
			ax_idx += 1

		for amp_key in sorted(per_obs_amp_keys):
			obs_name = amp_key[len('amplitude_'):]
			ax = axes_perobs[ax_idx]
			samples_joint = joint_inf.posterior[amp_key].values.flatten()
			ax.hist(samples_joint, bins=40, color=colors[-1], alpha=0.5, density=True,
			        label=f'Joint {obs_name}')
			for ind_inf, ind_label, ind_color in zip(inf_data_list[:-1], run_labels[:-1], colors[:-1]):
				if ind_label == obs_name and 'amplitude' in ind_inf.posterior:
					samples_ind = ind_inf.posterior['amplitude'].values.flatten()
					ax.hist(samples_ind, bins=40, color=ind_color, alpha=0.5, density=True,
					        label=ind_label)
			ax.set_xlabel(r'amplitude', fontsize=12)
			ax.set_title(obs_name, fontsize=12)
			ax.legend(fontsize=10)
			ax_idx += 1

		fig_perobs.suptitle(f'Per-obs v0 and amplitude — ID {ID}', fontsize=13)
		perobs_path = save_path.replace('.png', '_perobs.png')
		fig_perobs.savefig(perobs_path, dpi=200, bbox_inches='tight')
		plt.close(fig_perobs)
		print(f'  Saved per-obs comparison plot: {perobs_path}')


def define_corner_args(divergences = False, fill_contours = True, plot_contours = True, show_titles = True, quantiles = [0.16,0.5,0.84], var_names = ['PA', 'Va', 'i','r_t','sigma0'], labels = [r'$PA$', r'$i$', r'$V_a$', r'$r_t$', r'$\sigma_0$', r'$V_r$'], show_labels = True):
	"""
		Defines the cornerplot arguments
	"""

	CORNER_KWARGS = dict(
		smooth=2,
		label_kwargs=dict(fontsize=30),
		title_kwargs=dict(fontsize=20),
		quantiles=quantiles,
		plot_density=False,
		plot_datapoints=False,
		fill_contours=fill_contours,
		plot_contours=plot_contours,
		show_titles=show_titles,
		var_names = var_names,
		labels=labels,
		show_labels = show_labels,
		max_n_ticks=3,
		divergences=divergences)

	return CORNER_KWARGS

def plot_pp_cornerplot(data, kin_model, choice='real', PA=None, i=None, Va=None, r_t=None, sigma0=None, save=False, div = False, save_to_folder = None, name = None, prior = True):
	"""

			Plots cornerplot with both prior and posterior, only for the 4/5 central pixels in terms of flux (following Price et al 2021)

	"""
	#figure out what to do with this later
	if choice == 'model':

		v_r = Va * (2/pi) * np.arctan(2/r_t)

		truths = { 'PA': PA, 'i': i, 'Va': Va,
						  'r_t': r_t, 'sigma0': sigma0,'v_r': v_r}

		CORNER_KWARGS = define_corner_args(divergences = div, var_names=['PA', 'Va', 'i', 'r_t', 'sigma0', 'v_r'])

		fig = corner.corner(data, group='posterior', truths = truths, truth_color='crimson',
									color='blue', **CORNER_KWARGS)
			
		if prior:
			CORNER_KWARGS = define_corner_args(divergences = div, fill_contours = False, plot_contours = False, show_titles = False, var_names=['PA', 'Va', 'i', 'r_t', 'sigma0', 'v_r'])

			fig = corner.corner(data , group='prior', fig=fig, 
										color='lightgray', **CORNER_KWARGS)
			

		plt.savefig('testing/' + save_to_folder + '/' + name + '.png', dpi=500)
		plt.show()
		plt.close()

	if choice == 'real':

		# truths = { 'amplitude '}
		CORNER_KWARGS = define_corner_args(divergences = div, var_names = ['amplitude', 'r_eff', 'n','i','PA_morph'], labels = ['amplitude', r'$r_{\text{eff}}$', 'n','i',r'$PA_{\text{morph}}$'])

		fig = corner.corner(data, group='posterior',color='crimson', **CORNER_KWARGS, truths = [111,4.19,1,60,0 ],truth_color='blue' )
				
		CORNER_KWARGS = define_corner_args(divergences = div, fill_contours = False, plot_contours = False, show_titles = False,var_names = ['amplitude', 'r_eff', 'n','i','PA_morph'], labels=  ['amplitude', r'$r_{\text{eff}}$', 'n','i',r'$PA_{\text{morph}}$'], show_labels = False)

		fig = corner.corner(data, group='prior',fig=fig,color='thistle', **CORNER_KWARGS)

		if name == 'cornerplot_morph':
			plt.savefig('fitting_results/' + save_to_folder + '/' + name + '.png', dpi=500)
		else:
			plt.savefig('testing/' + save_to_folder + '/' + name + '.png', dpi=500)
		plt.show()
		plt.close()
