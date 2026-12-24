/***************************************************************************
 *
 * Author: "Sjors H.W. Scheres"
 * MRC Laboratory of Molecular Biology
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 2 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * This complete copyright notice must be included in any revised version of the
 * source code. Additional authorship citations may be added, but existing
 * author citations must be preserved.
 ***************************************************************************/
#include <algorithm>
#include "src/healpix_sampling.h"
#include "src/helix.h"
#include "src/acc/cuda/cuda_helix.h"
//#define DEBUG_SAMPLING
//#define DEBUG_CHECKSIZES
//#define DEBUG_HELICAL_ORIENTATIONAL_SEARCH

void HealpixSampling::clear()
{
	is_3D = false;
	isRelax = false;
	fn_sym = "C1";
	fn_sym_relax = "C1";
	limit_tilt = psi_step = offset_range = offset_step = helical_offset_step = psi_step_ori = offset_range_ori = offset_step_ori = 0.;
	random_perturbation = perturbation_factor = 0.;
	// Jun19,2015 - Shaoda, Helical refinement
	helical_offset_step = -1.;
	directions_ipix.clear();
	rot_angles.clear();
	tilt_angles.clear();
	psi_angles.clear();
	translations_x.clear();
	translations_y.clear();
	translations_z.clear();
	L_repository.clear();
	R_repository.clear();
	L_repository_relax.clear();
	R_repository_relax.clear();
	cached_dir_vecs.clear();
	cached_dir_bbox.clear();
	cached_ipix_to_idir.clear();
	dir_cache_valid = false;
	pgGroup = pgOrder = 0;
	pgGroupRelaxSym = pgOrderRelaxSym = 0;

}

void HealpixSampling::initialise(
		int ref_dim,
		bool do_3d_trans,
		bool do_changepsi,
		bool do_warnpsi,
		bool do_local_searches_helical,
		bool do_helical_refine,
		RFLOAT rise_Angst,
		RFLOAT twist_deg)
{

	if (ref_dim != -1)
		is_3D = (ref_dim == 3);

	// Set the symmetry relaxation flag
	isRelax = fn_sym_relax == "" ? false : true;

	// Set flag for x,y,z-translations
	is_3d_trans = do_3d_trans;

	// By default psi_step is approximate sampling of rot,tilt in 3D; and 10 degrees in 2D
	if (psi_step < 0)
	{
		if (is_3D)
			psi_step = 360. / (6 * ROUND(std::pow(2., healpix_order)));
		else
			psi_step = 10.;
	}

	if (perturbation_factor < 0. || perturbation_factor > 1.)
		REPORT_ERROR("HealpixSampling::initialise: random perturbation factor should be between 0 and 1.");

	if (is_3D)
	{
		healpix_base.Set(healpix_order, NEST);

		// Set up symmetry
		R_repository.clear();
		L_repository.clear();
		initialiseSymMats(fn_sym, pgGroup, pgOrder, R_repository, L_repository);

		// Set up symmetry matrices for symmetry relax
		if (fn_sym_relax != "")
		{
			if (fn_sym_relax[0] != 'C' && fn_sym_relax[0] != 'c')
				REPORT_ERROR("Sorry, symmetry relaxation is currently available only for cyclic (Cn) point groups. For other symmetries, please see https://github.com/3dem/relion/issues/796.");
			R_repository_relax.clear();
			L_repository_relax.clear();
			initialiseSymMats(fn_sym_relax, pgGroupRelaxSym, pgOrderRelaxSym, R_repository_relax, L_repository_relax);
		}
	}
	else
	{
		int t_nr_psi = CEIL(360./psi_step);
		if(t_nr_psi%32!=0 && do_changepsi)
		{

			// Force-adjust psi_step to be multiples of 32 (for efficient GPU calculations)
			t_nr_psi = CEIL((float)t_nr_psi / 32.0)*32;

			if (do_warnpsi)
				std::cout << " + WARNING: Changing psi sampling rate (before oversampling) to " <<  360./(RFLOAT)t_nr_psi << " degrees, for more efficient GPU calculations" << std::endl;

		}
		psi_step = 360./(RFLOAT)t_nr_psi;
		fn_sym = "C1"; // This may not be set yet if restarting a 2D run....
	}

	// Store the not-oversampled translations, and make sure oversampled sampling is 1 pixel
	//setTranslations();
	// May06,2015 - Shaoda & Sjors, Helical translational searches
	setTranslations(-1, -1, do_local_searches_helical, do_helical_refine, -1, rise_Angst, twist_deg);

	// Store the non-oversampled projection directions
	setOrientations(-1, -1.);

	// SHWS 27feb2020: Set original sampling rates to allow 2D/3D classifications using coarser ones in earlier iterations
	healpix_order_ori = healpix_order;
	psi_step_ori = psi_step;
	offset_range_ori = offset_range;
	offset_step_ori = offset_step;


}

void HealpixSampling::initialiseSymMats(FileName fn_sym_, int & pgGroup_,
    		int & pgOrder_, std::vector <Matrix2D<RFLOAT> > & R_repository_,
			std::vector <Matrix2D<RFLOAT> > & L_repository_)
{
	// Set up symmetry
	SymList SL;
	SL.isSymmetryGroup(fn_sym_, pgGroup_, pgOrder_);
	SL.read_sym_file(fn_sym_);

	// Precalculate (3x3) symmetry matrices
	Matrix2D<RFLOAT>  L(4, 4), R(4, 4);
	Matrix2D<RFLOAT>  Identity(3,3);
	Identity.initIdentity();
	R_repository_.clear();
	L_repository_.clear();
	R_repository_.push_back(Identity);
	L_repository_.push_back(Identity);
	for (int isym = 0; isym < SL.SymsNo(); isym++)
	{
		SL.get_matrices(isym, L, R);
		R.resize(3, 3);
		L.resize(3, 3);
		R_repository_.push_back(R);
		L_repository_.push_back(L);
	}

}

void HealpixSampling::resetRandomlyPerturbedSampling(RandomStream &rng)
{

	// Actual instance of random perturbation
	// Add to the random perturbation from the last iteration, so it keeps changing strongly...
	random_perturbation += rng.unif(0.5*perturbation_factor, perturbation_factor);
	random_perturbation = realWRAP(random_perturbation, -perturbation_factor, perturbation_factor);

}

void HealpixSampling::read(FileName fn_in)
{

    // Open input file
    std::ifstream in(fn_in.data(), std::ios_base::in);
    if (in.fail())
        REPORT_ERROR( (std::string) "HealpixSampling::readStar: File " + fn_in + " cannot be read." );

    MetaDataTable MD;

    // Read general stuff
    MD.readStar(in, "sampling_general");
    in.close();

    if (!MD.getValue(EMDL_SAMPLING_IS_3D, is_3D) ||
    	!MD.getValue(EMDL_SAMPLING_IS_3D_TRANS, is_3d_trans) ||
		!MD.getValue(EMDL_SAMPLING_PSI_STEP, psi_step) ||
		!MD.getValue(EMDL_SAMPLING_OFFSET_RANGE, offset_range) ||
		!MD.getValue(EMDL_SAMPLING_OFFSET_STEP, offset_step) ||
		!MD.getValue(EMDL_SAMPLING_PERTURBATION_FACTOR, perturbation_factor))
		REPORT_ERROR("HealpixSampling::readStar: incorrect sampling_general table");
    // Jun19,2015 - Shaoda, Helical translational searches, backward compatibility
    if (!MD.getValue(EMDL_SAMPLING_HELICAL_OFFSET_STEP, helical_offset_step))
    	helical_offset_step = -1.;

    // SHWS 27Feb2020: backwards compatibility: older star files will not yet have original sampling parameters, just use current ones
    if (!MD.getValue(EMDL_SAMPLING_OFFSET_STEP_ORI, offset_step_ori)) offset_step_ori = offset_step;
    if (!MD.getValue(EMDL_SAMPLING_OFFSET_RANGE_ORI, offset_range_ori)) offset_range_ori = offset_range;
    if (!MD.getValue(EMDL_SAMPLING_PSI_STEP_ORI, psi_step_ori)) psi_step_ori = psi_step;

	if (is_3D)
	{
		if (!MD.getValue(EMDL_SAMPLING_HEALPIX_ORDER, healpix_order) ||
			!MD.getValue(EMDL_SAMPLING_SYMMETRY, fn_sym) ||
			!MD.getValue(EMDL_SAMPLING_LIMIT_TILT, limit_tilt) )
			REPORT_ERROR("HealpixSampling::readStar: incorrect sampling_general table for 3D sampling");

		// For 3D samplings reset psi_step to -1:
		// By default it will then be set to the healpix sampling
		// Only if the --psi_step option is given on the command line it will be set to something different!
		psi_step = -1.;

	    // SHWS 27Feb2020: backwards compatibility: older star files will not yet have original sampling parameters, just use current ones
	    if (!MD.getValue(EMDL_SAMPLING_HEALPIX_ORDER_ORI, healpix_order_ori)) healpix_order_ori = healpix_order;

	}
	else
	{
		fn_sym = "irrelevant";
		limit_tilt = 0.;
		healpix_order = 0;
	}
	cached_dir_vecs.clear();
	cached_dir_bbox.clear();
	cached_ipix_to_idir.clear();
	dir_cache_valid = false;

}

void HealpixSampling::write(FileName fn_out)
{
	MetaDataTable MD;
	std::vector<char> io_buf(4ULL << 20);
	std::ofstream  fh;
	fh.rdbuf()->pubsetbuf(io_buf.data(), (std::streamsize)io_buf.size());
	FileName fn_tmp;

    fn_tmp = fn_out + "_sampling.star";
    const FileName fn_tmp_stage = fn_tmp + ".tmp";
    fh.open((fn_tmp_stage).c_str(), std::ios::out);
    if (!fh)
        REPORT_ERROR( (std::string)"HealpixSampling::write: Cannot write file: " + fn_tmp_stage);

    MD.setIsList(true);
    MD.addObject();
	MD.setName("sampling_general");
	MD.setValue(EMDL_SAMPLING_IS_3D, is_3D);
	MD.setValue(EMDL_SAMPLING_IS_3D_TRANS, is_3d_trans);
	if (is_3D)
	{
		MD.setValue(EMDL_SAMPLING_HEALPIX_ORDER, healpix_order);
		MD.setValue(EMDL_SAMPLING_SYMMETRY, fn_sym);
		MD.setValue(EMDL_SAMPLING_LIMIT_TILT, limit_tilt);
	}
	MD.setValue(EMDL_SAMPLING_PSI_STEP, psi_step);
	MD.setValue(EMDL_SAMPLING_OFFSET_RANGE, offset_range);
	MD.setValue(EMDL_SAMPLING_OFFSET_STEP, offset_step);
	// Jun19,2015 - Shaoda, Helical translational searches
	MD.setValue(EMDL_SAMPLING_HELICAL_OFFSET_STEP, helical_offset_step);
	MD.setValue(EMDL_SAMPLING_PERTURB, random_perturbation);
	MD.setValue(EMDL_SAMPLING_PERTURBATION_FACTOR, perturbation_factor);

	//27Feb2020 SHWS: write original sampling rates to allow 2D/3D classifications to use coarser ones in initial iterations
    MD.setValue(EMDL_SAMPLING_HEALPIX_ORDER_ORI, healpix_order_ori);
    MD.setValue(EMDL_SAMPLING_PSI_STEP_ORI, psi_step_ori);
    MD.setValue(EMDL_SAMPLING_OFFSET_RANGE_ORI, offset_range_ori);
    MD.setValue(EMDL_SAMPLING_OFFSET_STEP_ORI, offset_step_ori);

	MD.write(fh);

	// In the 3D case, also write a table with the sampled rot, tilt angles
	if (is_3D && NrDirections() > 0)
	{
		const size_t flush_thresh = (4ULL << 20);
		std::string out_buf;
		out_buf.reserve(std::min<size_t>(flush_thresh + 65536, (size_t)NrDirections() * 28 + 256));
		out_buf += "\n# version ";
		out_buf += integerToString(MetaDataTable::getCurrentVersion());
		out_buf += "\n\ndata_sampling_directions\n\nloop_ \n_";
		out_buf += EMDL::label2Str(EMDL_ORIENT_ROT);
		out_buf += " #1 \n_";
		out_buf += EMDL::label2Str(EMDL_ORIENT_TILT);
		out_buf += " #2 \n";

		char num_buf[32];
		auto appendDouble = [&](double v)
		{
			int n;
			if ((ABS(v) > 0. && ABS(v) < 0.001) || ABS(v) > 100000.)
				n = snprintf(num_buf, 13, (v < 0.) ? "%12.5e" : "%12.6e", v);
			else
				n = snprintf(num_buf, 13, (v < 0.) ? "%12.5f" : "%12.6f", v);
			const size_t len = (n > 0) ? (size_t)std::min(n, 12) : 0;
			out_buf.append(num_buf, len);
			out_buf.push_back(' ');
		};

		for (long int idir = 0; idir < NrDirections(); idir++)
		{
			RFLOAT rot, tilt;
			getDirection(idir, rot, tilt);
			appendDouble((double)rot);
			appendDouble((double)tilt);
			out_buf.push_back('\n');
			if (out_buf.size() >= flush_thresh)
			{
				fh.write(out_buf.data(), (std::streamsize)out_buf.size());
				out_buf.clear();
			}
		}
		out_buf += " \n";
		fh.write(out_buf.data(), (std::streamsize)out_buf.size());
	}

	// Close and atomically commit the file
	fh.flush();
	fh.close();
	if (!fh)
	{
		const int err = errno;
		std::remove(fn_tmp_stage.c_str());
		REPORT_ERROR((std::string)"HealpixSampling::write: failed writing file: " + fn_tmp + " (" + std::strerror(err) + ")");
	}
	if (std::rename(fn_tmp_stage.c_str(), fn_tmp.c_str()) != 0)
	{
		const int err = errno;
		std::remove(fn_tmp_stage.c_str());
		REPORT_ERROR((std::string)"HealpixSampling::write: failed renaming " + fn_tmp_stage + " to " + fn_tmp + " (" + std::strerror(err) + ")");
	}
}

void HealpixSampling::setTranslations(
		RFLOAT new_offset_step,
		RFLOAT new_offset_range,
		bool do_local_searches_helical,
		bool do_helical_refine,
		RFLOAT new_helical_offset_step,
		RFLOAT helical_rise_Angst,
		RFLOAT helical_twist_deg)
{
	// Ordinary single particles
	int maxp; // Max half nr samplings in all directions
	RFLOAT xoff, yoff, zoff, max2, old_offset_step, old_offset_range; // Offset lengths

	// Helical refinement
	int maxh; // Max half nr samplings in along helical axis
	RFLOAT h_range, old_helical_offset_step; // Translations along helical axis

	// Check old and new offsets
	old_offset_step = offset_step;  // can be < 0 ??????
	old_offset_range = offset_range;  // can be < 0 ??????
	old_helical_offset_step = helical_offset_step;  // can be < 0
	if ( (new_offset_step > 0.) && (new_offset_range >= 0.) )
	{
		offset_step = new_offset_step;
		offset_range = new_offset_range;
	}
	else
	{
		if (!(offset_step > 0.))
		{
			std::cerr << " offset_range= " << offset_range << " offset_step= " << offset_step << std::endl;
			REPORT_ERROR("HealpixSampling::setTranslations BUG %% Trying to set translations with uninitialised offset_step!");
		}
	}
	// Sometimes new offsets are set to -1, that means the old offsets remain unchanged.
	new_offset_step = offset_step;  // > 0
	new_offset_range = offset_range;  // >= 0

	// Ordinary single particles
	maxp = CEIL(offset_range / offset_step); // Perpendicular to helical axis (P1, P2)
	maxh = maxp;
	// Helical refinement
	if (do_helical_refine)
	{
		// Assume all helical parameters are valid (this should be checked before in ml_optimiser.cpp)
		helical_rise_Angst = fabs(helical_rise_Angst);
		helical_twist_deg = fabs(helical_twist_deg);

		// Search range (half) along helical axis = (-0.5 * rise, +0.5 * rise)
		h_range = (helical_rise_Angst / 2.);

		// If continue from old run or new offset is not applicable...
		if (new_helical_offset_step < 0.)
			new_helical_offset_step = old_helical_offset_step;

		// New_helical_offset_step is not OK.
		// (1) negative value
		// (2) larger than before (if there is a valid offset before)
		// (3) larger than new_offset_step
		// (4) samplings along helical axis is less than 3
		if ( (new_helical_offset_step < 0.)
				|| ( (new_helical_offset_step > old_helical_offset_step) && (old_helical_offset_step > 0.) )
				|| (new_helical_offset_step > new_offset_step)
				|| ((helical_rise_Angst / new_helical_offset_step) < 3.) )
		{
			// First try 'new_offset_step'
			new_helical_offset_step = new_offset_step;
			// Change to 'old_helical_offset_step' if the old is smaller
			if ( (old_helical_offset_step > 0.) && (new_helical_offset_step > old_helical_offset_step) )
				new_helical_offset_step = old_helical_offset_step;
			// New_helical_offset_step should be finer than 1/3 the helical rise
			if ( (helical_rise_Angst / new_helical_offset_step) < 3.)
				new_helical_offset_step = helical_rise_Angst / 3.;
		}

		maxh = CEIL(h_range / new_helical_offset_step); // Out of range samplings will be excluded next
		if (do_local_searches_helical) // Local searches along helical axis
		{
			// Local searches (2*2+1=5 samplings)
			if (maxh > 2)
				maxh = 2;
			// New helical offset step is smaller than 1/3 of the old one, samplings should be increased.
			if ( (old_helical_offset_step > 0.) && ((old_helical_offset_step / new_helical_offset_step) > 3) )
				maxh = FLOOR(old_helical_offset_step / new_helical_offset_step); // Use FLOOR here!
			// Local searches should not be wider than 1/3 of the helical rise
			if ( ((new_helical_offset_step * maxh) > (helical_rise_Angst / 6.)) )
			{
				maxh = FLOOR(helical_rise_Angst / 6. / new_helical_offset_step); // Use FLOOR here!
				if (maxh < 1) // At least we should do some searches...
					maxh = 1;
			}
		}
		// DEBUG - this should not happen
		if (maxh < 0)
			maxh = 0;
		helical_offset_step = new_helical_offset_step;
	}

	// DEBUG
	if ( (maxh < 0) || (maxp < 0) )
	{
		std::cerr << "maxh= " << maxh << " maxp= " << maxp << std::endl;
		REPORT_ERROR("HealpixSampling::setTranslations BUG %% No translations to set! ('maxh' or 'maxp' < 0)");
	}

	translations_x.clear();
	translations_y.clear();
	translations_z.clear();
	for (long int ix = -maxh; ix <= maxh; ix++)
	{
		// For helices use a different step size along helical axis X
		xoff = (do_helical_refine) ? (ix * helical_offset_step) : (ix * offset_step);
		// For helical refinement, exclude xoff outside the range of (-0.5 * rise, +0.5 * rise)
		if ( (do_helical_refine) && (ix != 0) && (fabs(xoff) > fabs(helical_rise_Angst / 2.)) )
			continue;

		for (long int iy = -maxp; iy <= maxp; iy++)
		{
			yoff = iy * offset_step;
			// For helices do not limit translations along helical axis X
			max2 = (do_helical_refine) ? (yoff * yoff) : (xoff * xoff + yoff * yoff);
			if (is_3d_trans)
			{
				for (long int iz = -maxp; iz <= maxp; iz++)
				{
					zoff = iz * offset_step;
					if ((max2 + zoff * zoff) <= (offset_range * offset_range))
					{
						translations_y.push_back(yoff);
						if (do_helical_refine) // Z axis corresponds to the helical axis in 3D subtomogram averaging !!!
						{
							translations_x.push_back(zoff);
							translations_z.push_back(xoff);
						}
						else
						{
							translations_x.push_back(xoff);
							translations_z.push_back(zoff);
						}

					}
				}
			}
			else
			{
				if (max2 < (offset_range * offset_range) + 0.001)  // +0.001 prevent precision errors in relion-3.1
				{
					translations_x.push_back(xoff);
					translations_y.push_back(yoff);
				}
			}
		}
	}
#ifdef DEBUG_SETTRANS
	std::cerr << " is_3d_trans= " << is_3d_trans << std::endl;
	for (int i = 0; i < translations_x.size(); i++)
		std::cerr << " translations_x[i]= " << translations_x[i] << std::endl;
#endif
	return;
}

/* Set only a single translation */
void HealpixSampling::addOneTranslation(
		RFLOAT offset_x,
		RFLOAT offset_y,
		RFLOAT offset_z,
		bool do_clear,
		bool do_helical_refine,
		RFLOAT rot_deg,
		RFLOAT tilt_deg,
		RFLOAT psi_deg)
{
	if (do_clear)
	{
		translations_x.clear();
		translations_y.clear();
		translations_z.clear();
	}
	if (do_helical_refine)
		transformCartesianAndHelicalCoords(offset_x, offset_y, offset_z, offset_x, offset_y, offset_z, rot_deg, tilt_deg, psi_deg, ((is_3d_trans) ? (3) : (2)), CART_TO_HELICAL_COORDS);
	translations_x.push_back(offset_x);
	translations_y.push_back(offset_y);
	if (is_3d_trans)
		translations_z.push_back(offset_z);
}

void HealpixSampling::setOrientations(int _order, RFLOAT _psi_step)
{

	// Initialise
	directions_ipix.clear();
	rot_angles.clear();
	tilt_angles.clear();
	psi_angles.clear();

	if (_order >= 0)
		healpix_order = _order;

	// Setup the HealPix object
	// For adaptive oversampling only precalculate the COARSE sampling!
	if (_order >= 0)
		healpix_base.Set(_order, NEST);

	// 3D directions
	if (is_3D)
	{
		RFLOAT rot, tilt;
		for (long int ipix = 0; ipix < healpix_base.Npix(); ipix++)
		{
			getDirectionFromHealPix(ipix, rot, tilt);

			// Push back as Matrix1D's in the vectors
			rot_angles.push_back(rot);
			tilt_angles.push_back(tilt);
			directions_ipix.push_back(ipix);


		}
//#define DEBUG_SAMPLING
#ifdef  DEBUG_SAMPLING
		writeAllOrientationsToBild("orients_all.bild", "1 0 0 ", 0.020);
#endif
		// Now remove symmetry-related pixels if not relaxing symmetry
		// TODO check size of healpix_base.max_pixrad
		if (!isRelax)
			removeSymmetryEquivalentPoints(0.5 * RAD2DEG(healpix_base.max_pixrad()));

#ifdef  DEBUG_SAMPLING
		writeAllOrientationsToBild("orients_sym.bild", "0 1 0 ", 0.021);
#endif

		// Also remove limited tilt angles
		removePointsOutsideLimitedTiltAngles();

#ifdef  DEBUG_SAMPLING
		if (ABS(limit_tilt) < 90.)
			writeAllOrientationsToBild("orients_tilt.bild", "1 1 0 ", 0.022);
#endif

	}
	else
	{
		rot_angles.push_back(0.);
		tilt_angles.push_back(0.);
		directions_ipix.push_back(-1);
	}

	// 2D in-plane angles
	// By default in 3D case: use more-or-less same psi-sampling as the 3D healpix object
	// By default in 2D case: use 5 degree
	if (_psi_step > 0.)
		psi_step = _psi_step;

	int nr_psi = CEIL(360./psi_step);
	RFLOAT psi;
	psi_step = 360./(RFLOAT)nr_psi;
	for (int ipsi = 0; ipsi < nr_psi; ipsi++)
	{
		psi = ipsi * psi_step;
		psi_angles.push_back(psi);
	}

	// Rebuild cached direction vectors & HEALPix ipix->idir lookup table
	rebuildDirectionCache();

//#define DEBUG_SAMPLING
#ifdef  DEBUG_SAMPLING
	writeAllOrientationsToBild("orients_final.bild", "1 0 0 ", 0.020);
#endif

}

void HealpixSampling::rebuildDirectionCache()
{
	const size_t n = rot_angles.size();
	cached_dir_vecs.resize(n);
	for (size_t idir = 0; idir < n; idir++)
	{
		const RFLOAT alpha = DEG2RAD(rot_angles[idir]);
		const RFLOAT beta  = DEG2RAD(tilt_angles[idir]);
		RFLOAT sa, ca, sb, cb;
#ifdef RELION_SINGLE_PRECISION
		SINCOSF(alpha, &sa, &ca);
		SINCOSF(beta,  &sb, &cb);
#else
		SINCOS(alpha, &sa, &ca);
		SINCOS(beta,  &sb, &cb);
#endif
		cached_dir_vecs[idir] = { sb * ca, sb * sa, cb };
	}

	// Wave 14A (D4a, adapted from moritztng/tt-cryo relion5-nzp-bbox-fast):
	// Precompute 64-direction axis-aligned bounding boxes on the unit sphere for O(N/64) block pruning.
	const size_t nblk = (n + DIR_BBOX_BLOCK - 1) / DIR_BBOX_BLOCK;
	cached_dir_bbox.resize(nblk);
	for (size_t b = 0; b < nblk; b++)
	{
		const size_t i0 = b * DIR_BBOX_BLOCK;
		const size_t i1 = std::min(i0 + DIR_BBOX_BLOCK, n);
		RFLOAT x0 = cached_dir_vecs[i0].x, x1 = x0;
		RFLOAT y0 = cached_dir_vecs[i0].y, y1 = y0;
		RFLOAT z0 = cached_dir_vecs[i0].z, z1 = z0;
		for (size_t i = i0 + 1; i < i1; i++)
		{
			const DirVec3 &v = cached_dir_vecs[i];
			if (v.x < x0) x0 = v.x; else if (v.x > x1) x1 = v.x;
			if (v.y < y0) y0 = v.y; else if (v.y > y1) y1 = v.y;
			if (v.z < z0) z0 = v.z; else if (v.z > z1) z1 = v.z;
		}
		cached_dir_bbox[b] = { x0, x1, y0, y1, z0, z1 };
	}

	cached_ipix_to_idir.clear();
	if (is_3D && !directions_ipix.empty() && directions_ipix[0] >= 0)
	{
		const long int npix = healpix_base.Npix();
		if (npix > 0)
		{
			cached_ipix_to_idir.assign(npix, -1);
			for (size_t idir = 0; idir < directions_ipix.size(); idir++)
			{
				const int ipix = directions_ipix[idir];
				if (ipix >= 0 && ipix < npix)
					cached_ipix_to_idir[ipix] = static_cast<int>(idir);
			}
		}
	}
	dir_cache_valid = true;
}

/* Set only a single orientation */
void HealpixSampling::addOneOrientation(RFLOAT rot, RFLOAT tilt, RFLOAT psi, bool do_clear)
{
	if (do_clear)
	{
		directions_ipix.clear();
		rot_angles.clear();
		tilt_angles.clear();
		psi_angles.clear();
	}
	dir_cache_valid = false;
	cached_dir_vecs.clear();
	cached_dir_bbox.clear();
	cached_ipix_to_idir.clear();

	// 3D directions
	if (is_3D)
	{
		rot_angles.push_back(rot);
		tilt_angles.push_back(tilt);
		directions_ipix.push_back(-1);
	}
	else
	{
		rot_angles.push_back(0.);
		tilt_angles.push_back(0.);
		directions_ipix.push_back(-1);
	}

	// in-plane rotation
	psi_angles.push_back(psi);


}


void HealpixSampling::writeAllOrientationsToBild(FileName fn_bild, std::string rgb, RFLOAT size)
{
    std::ofstream out;
    out.open (fn_bild.c_str());
    if (!out)
        REPORT_ERROR( (std::string)"HealpixSampling::writeAllOrientationsToBild: Cannot write file: " + fn_bild);


    out << ".color 1 0 0 \n";
    out << ".arrow 0 0 0 1 0 0 0.01 \n";
    out << ".color 0 1 0 \n";
    out << ".arrow 0 0 0  0 1 0 0.01 \n";
    out << ".color 0 0 1 \n";
    out << ".arrow 0 0 0 0 0 1 0.01 \n";


    Matrix1D<RFLOAT> v(3);
	out << ".color " << rgb << std::endl;

    //SHWS 31jul2024: writing of large STAR files on our ceph file system was very slow.
    //SHWS 31jul2024: writing big data blocks (100,000 lines) in one go is much, much faster
    std::ostringstream dataBlockStream;
	for (unsigned long int ipix = 0; ipix < rot_angles.size(); ipix++)
	{
		Euler_angles2direction(rot_angles[ipix], tilt_angles[ipix], v);
        dataBlockStream <<  ".sphere " << XX(v) << " " << YY(v) << " " << ZZ(v)  << " " <<  floatToString(size) << "\n";
        //out <<  ".sphere " << XX(v) << " " << YY(v) << " " << ZZ(v)  << " " <<  floatToString(size) << std::endl;

        if ((ipix+1)%100000 == 0)
        {
            out << dataBlockStream.str();
            dataBlockStream.str("");
            dataBlockStream.clear();
        }

    }

    out << dataBlockStream.str();

	out.close();

}

void HealpixSampling::writeNonZeroPriorOrientationsToBild(FileName fn_bild, RFLOAT rot_prior, RFLOAT tilt_prior,
		std::vector<int> &pointer_dir_nonzeroprior, std::string rgb, RFLOAT size)
{
    std::ofstream out;
    out.open (fn_bild.c_str());
    if (!out)
        REPORT_ERROR( (std::string)"HealpixSampling::writeNonZeroOrientationsToBild: Cannot write file: " + fn_bild);


    out << ".color 1 0 0 \n";
    out << ".arrow 0 0 0 1 0 0 0.01 \n";
    out << ".color 0 1 0 \n";
    out << ".arrow 0 0 0  0 1 0 0.01 \n";
    out << ".color 0 0 1 \n";
    out << ".arrow 0 0 0 0 0 1 0.01 \n";

    Matrix1D<RFLOAT> v(3);

	Euler_angles2direction(rot_prior, tilt_prior, v);
	out << ".color 1 0 0 \n";
	out <<  ".sphere " << XX(v) << " " << YY(v) << " " << ZZ(v) << " " <<  floatToString(size) << std::endl;

	out << ".color " << rgb << std::endl;

    //SHWS 31jul2024: writing of large STAR files on our ceph file system was very slow.
    //SHWS 31jul2024: writing big data blocks (100,000 lines) in one go is much, much faster
    std::ostringstream dataBlockStream;
	for (unsigned long int ipix = 0; ipix < pointer_dir_nonzeroprior.size(); ipix++)
	{
		long int idir = pointer_dir_nonzeroprior[ipix];
		Euler_angles2direction(rot_angles[idir], tilt_angles[idir], v);
		//out <<  ".sphere " << XX(v) << " " << YY(v) << " " << ZZ(v) << " " << floatToString(size) << std::endl;
        dataBlockStream <<  ".sphere " << XX(v) << " " << YY(v) << " " << ZZ(v) << " " << floatToString(size) << "\n";

        if ((ipix+1)%100000 == 0)
        {
            out << dataBlockStream.str();
            dataBlockStream.str("");
            dataBlockStream.clear();
        }

    }

    out << dataBlockStream.str();

	out.close();

}

RFLOAT HealpixSampling::calculateDeltaRot(Matrix1D<RFLOAT> my_direction, RFLOAT rot_prior)
{
	// Rotate the x,y-components of the direction, according to rot-prior
	Matrix1D< RFLOAT > my_rot_direction;
	Matrix2D< RFLOAT > A;
	rotation2DMatrix(rot_prior, A);
	my_rot_direction = A.inv() * my_direction;
	// Get component along the new Y-axis
	return fabs(ASIND(my_rot_direction(1)));
}

void HealpixSampling::selectOrientationsWithNonZeroPriorProbability(
		RFLOAT prior_rot, RFLOAT prior_tilt, RFLOAT prior_psi,
		RFLOAT sigma_rot, RFLOAT sigma_tilt, RFLOAT sigma_psi,
    	std::vector<int> &pointer_dir_nonzeroprior, std::vector<RFLOAT> &directions_prior,
    	std::vector<int> &pointer_psi_nonzeroprior, std::vector<RFLOAT> &psi_prior,
		bool do_bimodal_search_psi,
		RFLOAT sigma_cutoff, RFLOAT sigma_tilt_from_ninety, RFLOAT sigma_psi_from_zero)
{
	pointer_dir_nonzeroprior.clear();
	directions_prior.clear();
	// Do not check the mates again
	std::vector<bool> idir_flag(rot_angles.size(), false);

	if (is_3D)
	{
		// Precompute stack-friendly unit direction vectors (ensure cache is ready)
		const size_t n_dirs = rot_angles.size();
		const bool have_cache = dir_cache_valid && (cached_dir_vecs.size() == n_dirs);
		std::vector<DirVec3> fallback_vecs;
		const DirVec3* dir_vecs = NULL;
		if (have_cache)
		{
			dir_vecs = cached_dir_vecs.data();
		}
		else
		{
			fallback_vecs.resize(n_dirs);
			for (size_t idir = 0; idir < n_dirs; idir++)
			{
				const RFLOAT alpha = DEG2RAD(rot_angles[idir]);
				const RFLOAT beta  = DEG2RAD(tilt_angles[idir]);
				RFLOAT sa, ca, sb, cb;
#ifdef RELION_SINGLE_PRECISION
				SINCOSF(alpha, &sa, &ca);
				SINCOSF(beta,  &sb, &cb);
#else
				SINCOS(alpha, &sa, &ca);
				SINCOS(beta,  &sb, &cb);
#endif
				fallback_vecs[idir] = { sb * ca, sb * sa, cb };
			}
			dir_vecs = fallback_vecs.data();
		}

		// Helper: compute M_j^T * p = R_j * L_j^T * p, since p . (L_j * R_j^T * v) == (R_j * L_j^T * p) . v
		// Note: R_repository[0] and L_repository[0] are always Identity (initialiseSymMats), so start at j = 1.
		auto buildSymPriors = [&](const DirVec3 &p, bool include_sym, std::vector<DirVec3> &out_priors)
		{
			out_priors.clear();
			out_priors.reserve(include_sym ? std::max<size_t>(1, R_repository.size()) : 1);
			out_priors.push_back(p);
			if (!include_sym) return;
			for (size_t j = 1; j < R_repository.size(); j++)
			{
				const Matrix2D<RFLOAT> &L = L_repository[j];
				const Matrix2D<RFLOAT> &R = R_repository[j];
				// u = L^T * p
				const RFLOAT ux = L(0,0)*p.x + L(1,0)*p.y + L(2,0)*p.z;
				const RFLOAT uy = L(0,1)*p.x + L(1,1)*p.y + L(2,1)*p.z;
				const RFLOAT uz = L(0,2)*p.x + L(1,2)*p.y + L(2,2)*p.z;
				// q = R * u
				const RFLOAT qx = R(0,0)*ux + R(0,1)*uy + R(0,2)*uz;
				const RFLOAT qy = R(1,0)*ux + R(1,1)*uy + R(1,2)*uz;
				const RFLOAT qz = R(2,0)*ux + R(2,1)*uy + R(2,2)*uz;
				out_priors.push_back({ qx, qy, qz });
			}
		};

		// Precompute M_j = L_j * R_j^T in flat 3x3 arrays for sigma_rot-only / sigma_tilt-only branches
		struct SymMat3 { RFLOAT m[9]; };
		std::vector<SymMat3> sym_mats;
		if (((sigma_rot > 0.) != (sigma_tilt > 0.)) && !R_repository.empty())
		{
			sym_mats.resize(R_repository.size());
			for (size_t j = 0; j < R_repository.size(); j++)
			{
				const Matrix2D<RFLOAT> &L = L_repository[j];
				const Matrix2D<RFLOAT> &R = R_repository[j];
				// M = L * R^T -> M(r, c) = sum_k L(r, k) * R(c, k)
				for (int r = 0; r < 3; r++)
					for (int c = 0; c < 3; c++)
						sym_mats[j].m[r*3 + c] = L(r,0)*R(c,0) + L(r,1)*R(c,1) + L(r,2)*R(c,2);
			}
		}

		// Precompute prior90 sym priors once if needed
		std::vector<DirVec3> sym_priors90;
		if (sigma_tilt_from_ninety > 0.)
		{
			const DirVec3 p90 = { 1.0, 0.0, 0.0 }; // Euler_angles2direction(0., 90.)
			buildSymPriors(p90, true, sym_priors90);
		}

		RFLOAT sumprior = 0.;
		RFLOAT sumprior_withsigmafromzero = 0.;
		RFLOAT best_ang = 9999.;
		long int best_idir = -999;

		auto applyTiltFromNinety = [&](long int idir)
		{
			const DirVec3 &v = dir_vecs[idir];
			RFLOAT best_dot = -2.0;
			for (size_t j = 0; j < sym_priors90.size(); j++)
			{
				const RFLOAT dp = sym_priors90[j].x * v.x + sym_priors90[j].y * v.y + sym_priors90[j].z * v.z;
				if (dp > best_dot) best_dot = dp;
			}
			if (best_dot > 1.0) best_dot = 1.0;
			else if (best_dot < -1.0) best_dot = -1.0;
			RFLOAT diffang = ACOSD(best_dot);
			if (diffang < -180.)
				diffang = ABS(diffang + 360.);
			else if (diffang > 180.)
				diffang = ABS(diffang - 360.);
			diffang = ABS(diffang);

			long int mypos = pointer_dir_nonzeroprior.size() - 1;
			if (diffang > sigma_cutoff * sigma_tilt_from_ninety)
			{
				pointer_dir_nonzeroprior.pop_back();
				directions_prior.pop_back();
			}
			else
			{
				RFLOAT prior = gaussian1D(diffang, sigma_tilt_from_ninety, 0.);
				directions_prior[mypos] *= prior;
				sumprior_withsigmafromzero += directions_prior[mypos];
			}
		};

		if ( (sigma_rot > 0.) && (sigma_tilt > 0.) )
		{
			// Precompute prior direction and symmetry-rotated priors ONCE
			const RFLOAT pr_rad = DEG2RAD(prior_rot);
			const RFLOAT pt_rad = DEG2RAD(prior_tilt);
			RFLOAT spr, cpr, spt, cpt;
#ifdef RELION_SINGLE_PRECISION
			SINCOSF(pr_rad, &spr, &cpr);
			SINCOSF(pt_rad, &spt, &cpt);
#else
			SINCOS(pr_rad, &spr, &cpr);
			SINCOS(pt_rad, &spt, &cpt);
#endif
			const DirVec3 prior_dir = { spt * cpr, spt * spr, cpt };
			std::vector<DirVec3> sym_priors;
			buildSymPriors(prior_dir, !isRelax, sym_priors);

			const RFLOAT biggest_sigma = XMIPP_MAX(sigma_rot, sigma_tilt);
			const RFLOAT max_ang_deg = sigma_cutoff * biggest_sigma;
			const RFLOAT max_ang_rad = DEG2RAD(max_ang_deg);

			// Use O(accepted) HEALPix query_disc_inclusive when strictly safe (avoids Healpix pole/PI asserts)
			bool use_query_disc = have_cache && !cached_ipix_to_idir.empty()
				&& (n_dirs > 128) && !do_bimodal_search_psi;
			const double disc_margin = 2.0 * healpix_base.max_pixrad();
			const double query_rad = (double)max_ang_rad + disc_margin;
			if (use_query_disc && query_rad >= 1.4)
				use_query_disc = false;
			if (use_query_disc)
			{
				for (size_t j = 0; j < sym_priors.size(); j++)
				{
					const double pz = std::max(-1.0, std::min(1.0, (double)sym_priors[j].z));
					if (1.0 - pz * pz < 1e-6) // sin(theta) < 1e-3 -> unsafe near pole in Healpix_Base::query_disc
					{
						use_query_disc = false;
						break;
					}
				}
			}

			auto evalCandidate = [&](long int idir)
			{
				if (idir_flag[idir])
					return;
				const DirVec3 &v = dir_vecs[idir];
				RFLOAT best_dot = -2.0;
				for (size_t j = 0; j < sym_priors.size(); j++)
				{
					const RFLOAT dp = sym_priors[j].x * v.x + sym_priors[j].y * v.y + sym_priors[j].z * v.z;
					if (dp > best_dot) best_dot = dp;
				}
				if (best_dot > 1.0) best_dot = 1.0;
				else if (best_dot < -1.0) best_dot = -1.0;

				RFLOAT diffang = ACOSD(best_dot);
				if (diffang > 180.)
					diffang = ABS(diffang - 360.);
				if (do_bimodal_search_psi && (diffang > 90.))
					diffang = ABS(diffang - 180.);

				bool is_nonzero_pdf = false;
				if (diffang < max_ang_deg)
				{
					pointer_dir_nonzeroprior.push_back(idir);
					RFLOAT prior = gaussian1D(diffang, biggest_sigma, 0.);
					sumprior += prior;
					if (isRelax)
					{
						idir_flag[idir] = true;
						RFLOAT my_prior = prior / R_repository_relax.size();
						directions_prior.push_back(my_prior);
						findSymmetryMate(idir, my_prior, pointer_dir_nonzeroprior, directions_prior, idir_flag);
					}
					else
					{
						directions_prior.push_back(prior);
					}
					is_nonzero_pdf = true;
				}

				if (diffang < best_ang)
				{
					best_idir = idir;
					best_ang = diffang;
				}

				if (sigma_tilt_from_ninety > 0. && is_nonzero_pdf)
					applyTiltFromNinety(idir);
			};

			if (use_query_disc)
			{
				std::vector<int> candidates;
				std::vector<int> listpix;
				try
				{
					for (size_t j = 0; j < sym_priors.size(); j++)
					{
						const double px = sym_priors[j].x;
						const double py = sym_priors[j].y;
						const double pz = std::max(-1.0, std::min(1.0, (double)sym_priors[j].z));
						const double theta = acos(pz);
						double phi = atan2(py, px);
						if (phi < 0.0) phi += 2.0 * PI;
						listpix.clear();
						healpix_base.query_disc_inclusive(pointing(theta, phi), query_rad, listpix);
						for (size_t k = 0; k < listpix.size(); k++)
						{
							const int idir = cached_ipix_to_idir[listpix[k]];
							if (idir >= 0)
								candidates.push_back(idir);
						}
					}
				}
				catch (...)
				{
					// Healpix 2.15a query_disc can throw Message_error on rare near-pole/boundary rounding
					use_query_disc = false;
					candidates.clear();
				}

				if (use_query_disc)
				{
					std::sort(candidates.begin(), candidates.end());
					candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());

					for (size_t ci = 0; ci < candidates.size(); ci++)
						evalCandidate(candidates[ci]);

					// Exact fallback if no candidates survived (e.g. narrow sigma < pixrad or limit_tilt or sigma_tilt_from_ninety)
					if (directions_prior.size() == 0)
					{
						best_ang = 9999.;
						best_idir = -999;
						for (long int idir = 0; idir < (long int)n_dirs; idir++)
						{
							const DirVec3 &v = dir_vecs[idir];
							RFLOAT best_dot = -2.0;
							for (size_t j = 0; j < sym_priors.size(); j++)
							{
								const RFLOAT dp = sym_priors[j].x * v.x + sym_priors[j].y * v.y + sym_priors[j].z * v.z;
								if (dp > best_dot) best_dot = dp;
							}
							if (best_dot > 1.0) best_dot = 1.0;
							else if (best_dot < -1.0) best_dot = -1.0;
							RFLOAT diffang = ACOSD(best_dot);
							if (diffang > 180.) diffang = ABS(diffang - 360.);
							if (diffang < best_ang)
							{
								best_ang = diffang;
								best_idir = idir;
							}
						}
					}
				}
			}
			if (!use_query_disc)
			{
				// Wave 14A (D4a): 64-dir AABB block pruning for linear/bimodal/near-pole/wide fallback
				static const int d4_nzp_bbox_mode = []() {
					const char *e = std::getenv("RELION_NZP_BBOX");
					return (e && *e) ? std::atoi(e) : 1;
				}();
				const bool can_cos_prefilter = !do_bimodal_search_psi && (max_ang_deg < 179.9);
				const bool can_aabb_prune = (d4_nzp_bbox_mode > 0) && have_cache &&
					!cached_dir_bbox.empty() && (n_dirs > 128) &&
					((!do_bimodal_search_psi && max_ang_deg < 179.9) ||
					 (do_bimodal_search_psi && max_ang_deg < 89.9));
				const RFLOAT cos_cutoff = (can_cos_prefilter || can_aabb_prune) ? (cos(max_ang_rad) - 1e-6) : -2.0;
				RFLOAT global_best_dot = -2.0;

				auto scanDirRange = [&](size_t i0, size_t i1,
				                        std::vector<int> &out_ptr, std::vector<RFLOAT> &out_pri,
				                        std::vector<bool> &flag_arr, RFLOAT &out_sum,
				                        long int &out_best_idir, RFLOAT &out_best_ang, RFLOAT &out_best_dot,
				                        bool apply_tilt90)
				{
					for (size_t idir_u = i0; idir_u < i1; idir_u++)
					{
						const long int idir = (long int)idir_u;
						if (flag_arr[idir])
							continue;
						const DirVec3 &v = dir_vecs[idir];
						RFLOAT best_dot = -2.0;
						for (size_t j = 0; j < sym_priors.size(); j++)
						{
							const RFLOAT dp = sym_priors[j].x * v.x + sym_priors[j].y * v.y + sym_priors[j].z * v.z;
							if (dp > best_dot) best_dot = dp;
						}
						if (best_dot > 1.0) best_dot = 1.0;
						else if (best_dot < -1.0) best_dot = -1.0;

						if (can_cos_prefilter && best_dot < cos_cutoff)
						{
							if (best_dot > out_best_dot)
							{
								out_best_dot = best_dot;
								out_best_idir = idir;
								out_best_ang = ACOSD(best_dot);
							}
							continue;
						}

						RFLOAT diffang = ACOSD(best_dot);
						if (diffang > 180.)
							diffang = ABS(diffang - 360.);
						if (do_bimodal_search_psi && (diffang > 90.))
							diffang = ABS(diffang - 180.);

						bool is_nonzero_pdf = false;
						if (diffang < max_ang_deg)
						{
							out_ptr.push_back(idir);
							RFLOAT prior = gaussian1D(diffang, biggest_sigma, 0.);
							out_sum += prior;
							if (isRelax)
							{
								flag_arr[idir] = true;
								RFLOAT my_prior = prior / R_repository_relax.size();
								out_pri.push_back(my_prior);
								findSymmetryMate(idir, my_prior, out_ptr, out_pri, flag_arr);
							}
							else
							{
								out_pri.push_back(prior);
							}
							is_nonzero_pdf = true;
						}

						if (diffang < out_best_ang)
						{
							out_best_idir = idir;
							out_best_ang = diffang;
							out_best_dot = best_dot;
						}

						if (apply_tilt90 && sigma_tilt_from_ninety > 0. && is_nonzero_pdf)
							applyTiltFromNinety(idir);
					}
				};

				if (can_aabb_prune)
				{
					const size_t nblk = cached_dir_bbox.size();
					for (size_t b = 0; b < nblk; b++)
					{
						const DirBBox &bb = cached_dir_bbox[b];
						RFLOAT ub = -2.0;
						for (size_t j = 0; j < sym_priors.size(); j++)
						{
							const RFLOAT px = sym_priors[j].x, py = sym_priors[j].y, pz = sym_priors[j].z;
							const RFLOAT bx = (px >= 0.) ? (px * bb.x1) : (px * bb.x0);
							const RFLOAT by = (py >= 0.) ? (py * bb.y1) : (py * bb.y0);
							const RFLOAT bz = (pz >= 0.) ? (pz * bb.z1) : (pz * bb.z0);
							const RFLOAT dpos = bx + by + bz;
							if (dpos > ub) ub = dpos;
							if (do_bimodal_search_psi)
							{
								const RFLOAT bnx = (px >= 0.) ? (-px * bb.x0) : (-px * bb.x1);
								const RFLOAT bny = (py >= 0.) ? (-py * bb.y0) : (-py * bb.y1);
								const RFLOAT bnz = (pz >= 0.) ? (-pz * bb.z0) : (-pz * bb.z1);
								const RFLOAT dneg = bnx + bny + bnz;
								if (dneg > ub) ub = dneg;
							}
						}
						if (ub < cos_cutoff)
							continue;
						const size_t i0 = b * DIR_BBOX_BLOCK;
						const size_t i1 = std::min(i0 + DIR_BBOX_BLOCK, n_dirs);
						scanDirRange(i0, i1, pointer_dir_nonzeroprior, directions_prior, idir_flag, sumprior, best_idir, best_ang, global_best_dot, true);
					}

					// Guarantee valid best_idir even if every block was pruned (0 directions within max_ang_deg)
					if (pointer_dir_nonzeroprior.empty())
					{
						best_ang = 999.;
						best_idir = -1;
						for (long int idir = 0; idir < (long int)n_dirs; idir++)
						{
							const DirVec3 &v = dir_vecs[idir];
							RFLOAT best_dot = -2.0;
							for (size_t j = 0; j < sym_priors.size(); j++)
							{
								const RFLOAT dp = sym_priors[j].x * v.x + sym_priors[j].y * v.y + sym_priors[j].z * v.z;
								if (dp > best_dot) best_dot = dp;
							}
							if (best_dot > 1.0) best_dot = 1.0;
							else if (best_dot < -1.0) best_dot = -1.0;
							RFLOAT diffang = ACOSD(best_dot);
							if (diffang > 180.) diffang = ABS(diffang - 360.);
							if (do_bimodal_search_psi && (diffang > 90.)) diffang = ABS(diffang - 180.);
							if (diffang < best_ang)
							{
								best_ang = diffang;
								best_idir = idir;
							}
						}
					}

					if (d4_nzp_bbox_mode == 2 && sigma_tilt_from_ninety <= 0.)
					{
						std::vector<int> ref_ptr;
						std::vector<RFLOAT> ref_pri;
						std::vector<bool> ref_flag(n_dirs, false);
						RFLOAT ref_sum = 0., ref_best_ang = 999., ref_best_dot = -2.0;
						long int ref_best_idir = -1;
						scanDirRange(0, n_dirs, ref_ptr, ref_pri, ref_flag, ref_sum, ref_best_idir, ref_best_ang, ref_best_dot, false);
						if (ref_ptr != pointer_dir_nonzeroprior || ref_pri.size() != directions_prior.size() ||
						    (pointer_dir_nonzeroprior.empty() && ref_best_idir != best_idir))
							REPORT_ERROR("RELION_NZP_BBOX=2 self-check mismatch against linear scan");
					}
				}
				else
				{
					scanDirRange(0, n_dirs, pointer_dir_nonzeroprior, directions_prior, idir_flag, sumprior, best_idir, best_ang, global_best_dot, true);
				}
			}
		}
		else if (sigma_rot > 0.)
		{
			// Precompute A_inv row 1 for calculateDeltaRot: A = [[c, s], [-s, c]] or [[c, -s], [s, c]]
			Matrix2D<RFLOAT> A_rot;
			rotation2DMatrix(prior_rot, A_rot);
			Matrix2D<RFLOAT> A_inv = A_rot.inv();
			const RFLOAT r10 = A_inv(1, 0), r11 = A_inv(1, 1);

			for (long int idir = 0; idir < (long int)n_dirs; idir++)
			{
				if (idir_flag[idir]) continue;
				const DirVec3 &v = dir_vecs[idir];
				RFLOAT diffang = fabs(ASIND(std::max((RFLOAT)-1.0, std::min((RFLOAT)1.0, r10 * v.x + r11 * v.y))));
				RFLOAT best_diffang = diffang;
				for (size_t j = 0; j < sym_mats.size(); j++)
				{
					const RFLOAT* m = sym_mats[j].m;
					const RFLOAT sx = m[0]*v.x + m[1]*v.y + m[2]*v.z;
					const RFLOAT sy = m[3]*v.x + m[4]*v.y + m[5]*v.z;
					diffang = fabs(ASIND(std::max((RFLOAT)-1.0, std::min((RFLOAT)1.0, r10 * sx + r11 * sy))));
					if (diffang < best_diffang) best_diffang = diffang;
				}
				bool is_nonzero_pdf = false;
				if (best_diffang < sigma_cutoff * sigma_rot)
				{
					RFLOAT prior = gaussian1D(best_diffang, sigma_rot, 0.);
					pointer_dir_nonzeroprior.push_back(idir);
					directions_prior.push_back(prior);
					sumprior += prior;
					is_nonzero_pdf = true;
				}
				if (best_diffang < best_ang)
				{
					best_idir = idir;
					best_ang = diffang;
				}
				if (sigma_tilt_from_ninety > 0. && is_nonzero_pdf)
					applyTiltFromNinety(idir);
			}
		}
		else if (sigma_tilt > 0.)
		{
			for (long int idir = 0; idir < (long int)n_dirs; idir++)
			{
				if (idir_flag[idir]) continue;
				const DirVec3 &v = dir_vecs[idir];
				RFLOAT diffang = ABS(tilt_angles[idir] - prior_tilt);
				if (diffang > 180.) diffang = ABS(diffang - 360.);
				RFLOAT best_diffang = diffang;
				for (size_t j = 0; j < sym_mats.size(); j++)
				{
					const RFLOAT* m = sym_mats[j].m;
					const RFLOAT sz = std::max((RFLOAT)-1.0, std::min((RFLOAT)1.0, m[6]*v.x + m[7]*v.y + m[8]*v.z));
					const RFLOAT sym_tilt = ACOSD(sz);
					diffang = ABS(sym_tilt - prior_tilt);
					if (diffang > 180.) diffang = ABS(diffang - 360.);
					if (diffang < best_diffang) best_diffang = diffang;
				}
				bool is_nonzero_pdf = false;
				if (best_diffang < sigma_cutoff * sigma_tilt)
				{
					RFLOAT prior = gaussian1D(best_diffang, sigma_tilt, 0.);
					pointer_dir_nonzeroprior.push_back(idir);
					directions_prior.push_back(prior);
					sumprior += prior;
					is_nonzero_pdf = true;
				}
				if (best_diffang < best_ang)
				{
					best_idir = idir;
					best_ang = diffang;
				}
				if (sigma_tilt_from_ninety > 0. && is_nonzero_pdf)
					applyTiltFromNinety(idir);
			}
		}
		else
		{
			for (long int idir = 0; idir < (long int)n_dirs; idir++)
			{
				if (idir_flag[idir]) continue;
				pointer_dir_nonzeroprior.push_back(idir);
				directions_prior.push_back(1.);
				sumprior += 1.;
				if (sigma_tilt_from_ninety > 0.)
					applyTiltFromNinety(idir);
			}
		}

		//Normalise the prior probability distribution to have sum 1 over all psi-angles
		for (long int idir = 0; idir < directions_prior.size(); idir++)
		{
			if (sigma_tilt_from_ninety > 0.)
				directions_prior[idir] /= sumprior_withsigmafromzero;
			else
				directions_prior[idir] /= sumprior;
		}

		// If there were no directions at all, just select the single nearest one:
		if (directions_prior.size() == 0)
		{
			pointer_dir_nonzeroprior.push_back(best_idir);
			//std::cerr<<"No direction has been found"<<std::endl;
			if (best_idir < 0)
				REPORT_ERROR("HealpixSampling::selectOrientationsWithNonZeroPriorProbability BUG: best_idir < 0");
			if (isRelax)
			{
				idir_flag[best_idir] = true;
				RFLOAT my_prior = 1./R_repository_relax.size();
				directions_prior.push_back(my_prior);
				findSymmetryMate(best_idir, my_prior, pointer_dir_nonzeroprior, directions_prior, idir_flag);
			}
			else
				directions_prior.push_back(1.);
		}

#ifdef  DEBUG_SAMPLING
		writeNonZeroPriorOrientationsToBild("orients_local.bild", prior_rot, prior_tilt, pointer_dir_nonzeroprior, "0 0 1", 0.023);
		std::cerr << " directions_prior.size()= " << directions_prior.size() << " pointer_dir_nonzeroprior.size()= " << pointer_dir_nonzeroprior.size() << std::endl;
		std::cerr << " sumprior= " << sumprior << std::endl;
		char c;
		std::cerr << "Written orients_local.bild for prior on angles ("<<prior_rot<<","<<prior_tilt<<") Press any key to continue.." << std::endl;
		std::cin >> c;
#endif

	}
	else
	{
		pointer_dir_nonzeroprior.push_back(0);
		directions_prior.push_back(1.);
	}

	// Psi-angles
	pointer_psi_nonzeroprior.clear();
	psi_prior.clear();

	RFLOAT sumprior = 0.;
	RFLOAT sumprior_withsigmafromzero = 0.;
	RFLOAT best_diff = 9999.;
	long int best_ipsi = -999;
	for (long int ipsi = 0; ipsi < psi_angles.size(); ipsi++)
	{
		bool is_nonzero_pdf = false;
		// Sjors 12jul2017: for small tilt-angles, rot-angle may become anything, psi-angle then follows that
		// Therefore, psi-prior may be completely wrong.... The following line would however be a very expensive fix....
		//if (sigma_psi > 0. && prior_tilt > 10.)
		if (sigma_psi > 0.)
		{
			RFLOAT diffpsi = ABS(psi_angles[ipsi] - prior_psi);
			if (diffpsi > 180.)
				diffpsi = ABS(diffpsi - 360.);
			if (do_bimodal_search_psi && (diffpsi > 90.))
				diffpsi = ABS(diffpsi - 180.);

			// Only consider differences within sigma_cutoff * sigma_psi
			if (diffpsi < sigma_cutoff * sigma_psi)
			{
				RFLOAT prior = gaussian1D(diffpsi, sigma_psi, 0.);
				pointer_psi_nonzeroprior.push_back(ipsi);
				psi_prior.push_back(prior);
				sumprior += prior;
				is_nonzero_pdf = true;

				// TMP DEBUGGING
				if (prior == 0.)
				{
					std::cerr << " psi_angles[ipsi]= " << psi_angles[ipsi] << " prior_psi= " << prior_psi << std::endl;
					std::cerr << " diffpsi= " << diffpsi << " sigma_cutoff= " << sigma_cutoff << " sigma_psi= " << sigma_psi << std::endl;
					REPORT_ERROR("prior on psi is zero!");
				}

			}

			// Keep track of the nearest sampling point
			if (diffpsi < best_diff)
			{
				best_ipsi = ipsi;
				best_diff = diffpsi;
			}
		}
		else
		{
			pointer_psi_nonzeroprior.push_back(ipsi);
			psi_prior.push_back(1.);
			sumprior += 1.;
			is_nonzero_pdf = true;
		}

		// For priors on deviations from 0 psi angles in multi-body refinement
		if (sigma_psi_from_zero > 0. && is_nonzero_pdf)
		{
			long int mypos = pointer_psi_nonzeroprior.size() - 1;
			// Check psi angle is within sigma_cutoff*sigma_psi_from_zero
			RFLOAT diff_psi = psi_angles[ipsi];
			if (diff_psi > 180.)
				diff_psi -= 360.;
			else if (diff_psi < -180.)
				diff_psi += 360.;
			diff_psi = ABS(diff_psi);
			if (diff_psi > sigma_cutoff * sigma_psi_from_zero)
			{
				pointer_psi_nonzeroprior.pop_back();
				psi_prior.pop_back();
			}
			else
			{
				RFLOAT prior = gaussian1D(diff_psi, sigma_psi_from_zero, 0.);
				psi_prior[mypos] *= prior;
				sumprior_withsigmafromzero += psi_prior[mypos];
			}
		}

	} // end for ipsi
	// Normalise the prior probability distribution to have sum 1 over all psi-angles
	for (long int ipsi = 0; ipsi < psi_prior.size(); ipsi++)
	{
		if (sigma_psi_from_zero > 0.)
			psi_prior[ipsi] /= sumprior_withsigmafromzero;
		else
			psi_prior[ipsi] /= sumprior;
	}

	// If there were no directions at all, just select the single nearest one:
	if (psi_prior.size() == 0)
	{
		if (best_ipsi < 0)
			REPORT_ERROR("HealpixSampling::selectOrientationsWithNonZeroPriorProbability BUG: best_ipsi < 0");
		pointer_psi_nonzeroprior.push_back(best_ipsi);
		psi_prior.push_back(1.);
	}

#ifdef  DEBUG_SAMPLING
	std::cerr << " psi_angles.size()= " << psi_angles.size() << " psi_step= " << psi_step << std::endl;
	std::cerr << " psi_prior.size()= " << psi_prior.size() << " pointer_psi_nonzeroprior.size()= " << pointer_psi_nonzeroprior.size() << " sumprior= " << sumprior << std::endl;
#endif
	return;
}

void HealpixSampling::findSymmetryMate(long int idir_, RFLOAT prior_,
    		std::vector<int> &pointer_dir_nonzeroprior,
			std::vector<RFLOAT> &directions_prior, std::vector<bool> &idir_flag)
{

	Matrix1D<RFLOAT> my_direction, sym_direction;
	RFLOAT angular_sampling = DEG2RAD(360. / (6 * ROUND(std::pow(2., healpix_order)))) * 2; // Calculate the search radius
	// Direction for the best-matched Healpix index
	Euler_angles2direction(rot_angles[idir_], tilt_angles[idir_], my_direction);

	// Find the best symmetry mates in the HealPix library
	for (int i = 1; i < R_repository_relax.size(); i++)
	{
		int best_direction_index;
		std::vector<int> listpix; // Array with the list of indices for the neighbors
		RFLOAT alpha;  // For Rot
		RFLOAT beta;   // For Theta

		sym_direction =  L_repository_relax[i] * (my_direction.transpose() * R_repository_relax[i]).transpose();
		Euler_direction2angles(sym_direction, alpha, beta);
		
		alpha = DEG2RAD(alpha);
		beta  = DEG2RAD(beta);
		pointing prior_direction_pointing(beta, alpha); // Object required by healpix function
     	healpix_base.query_disc(prior_direction_pointing, angular_sampling, listpix); // Search healpix for closest indices
     	best_direction_index = listpix[0];
     	// If there are more than one neighbors then select the best
		if (listpix.size() > 1)
     	{
			Matrix1D<RFLOAT> current_direction;
			Euler_angles2direction(rot_angles[best_direction_index], tilt_angles[best_direction_index], current_direction);
     		RFLOAT best_dotProduct = dotProduct(sym_direction, current_direction);
     		for (long int j = 1; j < listpix.size(); j++)
     		{
     			int current_index = listpix[j];
     			// Assuming sigma_tilt and sigma_rot are set
     			// Get the current direction
     			Euler_angles2direction(rot_angles[current_index], tilt_angles[current_index], current_direction);
     			RFLOAT my_dotProduct = dotProduct(sym_direction, current_direction);
     			if (my_dotProduct > best_dotProduct && 	idir_flag[current_index] != true)
     			{
     				best_direction_index = current_index;
     				best_dotProduct = my_dotProduct;
     			}
     		}
     	}

		// Now we have the best symmetry mate index
     	pointer_dir_nonzeroprior.push_back(best_direction_index);
		directions_prior.push_back(prior_);
		idir_flag[best_direction_index] = true;
	}
}

void HealpixSampling::selectOrientationsWithNonZeroPriorProbabilityFor3DHelicalReconstruction(
		RFLOAT prior_rot, RFLOAT prior_tilt, RFLOAT prior_psi,
		RFLOAT sigma_rot, RFLOAT sigma_tilt, RFLOAT sigma_psi,
		std::vector<int> &pointer_dir_nonzeroprior, std::vector<RFLOAT> &directions_prior,
		std::vector<int> &pointer_psi_nonzeroprior, std::vector<RFLOAT> &psi_prior,
		bool do_auto_refine_local_searches,
		RFLOAT prior_psi_flip_ratio,
		RFLOAT prior_rot_flip_ratio,  // KThurber
		RFLOAT sigma_cutoff)
{
	// Helical references are always along Z axis in 3D helical reconstructions
	// Therefore tilt priors are usually not far from 90 degrees
	// Tilt~0 problem: if tilt=0 or 180 degrees, a change in rot is equal to some changes in psi
	// If tilt priors are estimated around 0 or 180 degrees for a segment, this segment must be rubbish
	// So tilt~0 problem does not impact helical reconstruction
	// Because if user provides this rubbish segment, just let it have any orientations and it will give out rubbish
	// Just throw a warning message for this rubbish segment
	// If tilt~0 problem is ignored, I can implement 2D Gaussian priors for rot-tilt pairs
	// This can be more accurate than previous implementation
	// It also saves time when sigma_rot is much larger than sigma_tilt (during local searches in 3D auto-refine)

	RFLOAT prior_psi_flip_ratio_thres_min = 0.01;
	RFLOAT prior_rot_flip_ratio_thres_min = 0.01; 	// KThurber

	pointer_dir_nonzeroprior.clear();
	directions_prior.clear();

	if (is_3D)
	{
		const int helix_opt = relion_helix::optMode();
		const bool helix_bug_compat = relionHelixStockBugCompat();
		const long int nr_dirs = (long int)rot_angles.size();
		const int nr_sym = (int)R_repository.size();
		RFLOAT sumprior_dbg = 0.;

		auto runStock3DHelicalDirLoop = [&](std::vector<int> &out_ptr, std::vector<RFLOAT> &out_prior)
		{
			out_ptr.clear();
			out_prior.clear();
			RFLOAT sumprior = 0.;
			RFLOAT best_ang = 9999.;
			long int best_idir = -999;
			for (long int idir = 0; idir < nr_dirs; idir++)
			{
				if ( (sigma_rot > 0.) && (sigma_tilt > 0.) )
				{
					Matrix1D<RFLOAT> prior_direction, my_direction, sym_direction, best_direction;
					Euler_angles2direction(prior_rot, prior_tilt, prior_direction);
					Euler_angles2direction(rot_angles[idir], tilt_angles[idir], my_direction);

					RFLOAT best_dotProduct = dotProduct(prior_direction, my_direction);
					best_direction = my_direction;
					for (int j = 0; j < nr_sym; j++)
					{
						sym_direction = L_repository[j] * (my_direction.transpose() * R_repository[j]).transpose();
						RFLOAT my_dotProduct = dotProduct(prior_direction, sym_direction);
						if (my_dotProduct > best_dotProduct)
						{
							best_direction = sym_direction;
							best_dotProduct = my_dotProduct;
						}
					}

					if (!do_auto_refine_local_searches)
					{
						if (prior_psi_flip_ratio > -1.)
						{
							Matrix1D<RFLOAT> my_direction2, sym_direction2, best_direction2;
							Euler_angles2direction(rot_angles[idir], (180. - tilt_angles[idir]), my_direction2);

							RFLOAT best_dotProduct2 = dotProduct(prior_direction, my_direction2);
							best_direction2 = my_direction2;
							for (int j = 0; j < nr_sym; j++)
							{
								sym_direction2 = L_repository[j] * (my_direction2.transpose() * R_repository[j]).transpose();
								RFLOAT my_dotProduct2 = dotProduct(prior_direction, sym_direction2);
								if (my_dotProduct2 > best_dotProduct2)
								{
									best_direction2 = sym_direction2;
									best_dotProduct2 = my_dotProduct2;
								}
							}

							if (best_dotProduct2 > best_dotProduct)
							{
								best_dotProduct = best_dotProduct2;
								best_direction = best_direction2;
							}
						}
					}

					RFLOAT sym_rot, sym_tilt, diff_rot, diff_tilt, diffang;
					Euler_direction2angles(best_direction, sym_rot, sym_tilt);
					diff_rot = ABS(sym_rot - prior_rot);
					if (diff_rot > 180.)
						diff_rot = ABS(diff_rot - 360.);

					bool is_rot_flipped = false;
					if (!do_auto_refine_local_searches)
					{
						if (diff_rot > 90.)
						{
							diff_rot = ABS(diff_rot - 180.);
							is_rot_flipped = true;
						}
					}

					diff_tilt = ABS(sym_tilt - prior_tilt);
					if (diff_tilt > 180.)
						diff_tilt = ABS(diff_tilt - 360.);
					diffang = sqrt((diff_rot * diff_rot) + (diff_tilt * diff_tilt));
					if ( (diff_rot < sigma_cutoff * sigma_rot) && (diff_tilt < sigma_cutoff * sigma_tilt) )
					{
						RFLOAT prior = gaussian2D(diff_rot, diff_tilt, sigma_rot, sigma_tilt, 0.);
						if (!do_auto_refine_local_searches)
						{
							if (is_rot_flipped)
								prior *= prior_rot_flip_ratio;
							else
								prior *= (1. - prior_rot_flip_ratio);
						}
						out_ptr.push_back(idir);
						out_prior.push_back(prior);
						sumprior += prior;
					}

					if (diffang < best_ang)
					{
						best_idir = idir;
						best_ang = diffang;
					}
				}
				else if (sigma_tilt > 0.)
				{
					Matrix1D<RFLOAT> my_direction, sym_direction;
					RFLOAT sym_rot, sym_tilt;
					Euler_angles2direction(rot_angles[idir], tilt_angles[idir], my_direction);

					RFLOAT diffang = ABS(tilt_angles[idir] - prior_tilt);
					if (diffang > 180.)
						diffang = ABS(diffang - 360.);
					RFLOAT best_diffang = diffang;
					for (int j = 0; j < nr_sym; j++)
					{
						sym_direction = L_repository[j] * (my_direction.transpose() * R_repository[j]).transpose();
						Euler_direction2angles(sym_direction, sym_rot, sym_tilt);
						diffang = ABS(sym_tilt - prior_tilt);
						if (diffang > 180.)
							diffang = ABS(diffang - 360.);
						if (diffang < best_diffang)
							best_diffang = diffang;
					}

					if (!do_auto_refine_local_searches)
					{
						if (prior_psi_flip_ratio > -1.)
						{
							Matrix1D<RFLOAT> my_direction2, sym_direction2;
							sym_tilt = 180. - tilt_angles[idir];
							Euler_angles2direction(rot_angles[idir], sym_tilt, my_direction2);

							diffang = ABS(sym_tilt - prior_tilt);
							if (diffang > 180.)
								diffang = ABS(diffang - 360.);
							if (diffang < best_diffang)
								best_diffang = diffang;
							for (int j = 0; j < nr_sym; j++)
							{
								sym_direction2 = L_repository[j] * (my_direction2.transpose() * R_repository[j]).transpose();
								Euler_direction2angles(sym_direction2, sym_rot, sym_tilt);
								diffang = ABS(sym_tilt - prior_tilt);
								if (diffang > 180.)
									diffang = ABS(diffang - 360.);
								if (diffang < best_diffang)
									best_diffang = diffang;
							}
						}
					}

					if (best_diffang < sigma_cutoff * sigma_tilt)
					{
						RFLOAT prior = gaussian1D(best_diffang, sigma_tilt, 0.);
						out_ptr.push_back(idir);
						out_prior.push_back(prior);
						sumprior += prior;
					}

					if (best_diffang < best_ang)
					{
						best_idir = idir;
						best_ang = helix_bug_compat ? diffang : best_diffang;
					}
				}
				else if (sigma_rot > 0.)
				{
					REPORT_ERROR("healpix_sampling.cpp::selectOrientationsWithNonZeroPriorProbabilityFor3DHelicalReconstruction() BUG: Rot but not tilt prior exists! It is not reasonable for 3D helical reconstruction!");
				}
				else
				{
					out_ptr.push_back(idir);
					out_prior.push_back(1.);
					sumprior += 1.;
				}
			}
			for (long int idir = 0; idir < (long int)out_prior.size(); idir++)
				out_prior[idir] /= sumprior;
			if (out_prior.size() == 0)
			{
				if (best_idir < 0)
					REPORT_ERROR("HealpixSampling::selectOrientationsWithNonZeroPriorProbability BUG: best_idir < 0");
				out_ptr.push_back(best_idir);
				out_prior.push_back(1.);
			}
		};

		if (helix_opt <= 0)
		{
			runStock3DHelicalDirLoop(pointer_dir_nonzeroprior, directions_prior);
		}
		else
		{
			// Fast hoisted zero-allocation 3D helical prior selection (RELION_HELIX_OPT=1|2)
			struct FlatMat3 { RFLOAT m[9]; };
			std::vector<FlatMat3> sym_mats;
			if (nr_sym > 0)
			{
				sym_mats.resize((size_t)nr_sym);
				for (int j = 0; j < nr_sym; j++)
				{
					const Matrix2D<RFLOAT> &L = L_repository[j];
					const Matrix2D<RFLOAT> &R = R_repository[j];
					for (int r = 0; r < 3; r++)
						for (int c = 0; c < 3; c++)
							sym_mats[(size_t)j].m[r * 3 + c] =
								L(r, 0) * R(c, 0) + L(r, 1) * R(c, 1) + L(r, 2) * R(c, 2);
				}
			}

			auto dir2angles = [](RFLOAT vx, RFLOAT vy, RFLOAT vz, RFLOAT &alpha, RFLOAT &beta)
			{
				const RFLOAT len = sqrt(vx * vx + vy * vy + vz * vz);
				if (len > (RFLOAT)0.)
				{
					const RFLOAT inv = (RFLOAT)1. / len;
					vx *= inv; vy *= inv; vz *= inv;
				}
				if (vz > (RFLOAT)1.) vz = (RFLOAT)1.;
				else if (vz < (RFLOAT)-1.) vz = (RFLOAT)-1.;
				alpha = RAD2DEG(atan2(vy, vx));
				beta = RAD2DEG(acos(vz));
				if ((fabs(beta) < (RFLOAT)0.001) || (fabs(beta - (RFLOAT)180.) < (RFLOAT)0.001))
					alpha = (RFLOAT)0.;
			};

			auto dir2tilt = [](RFLOAT vx, RFLOAT vy, RFLOAT vz) -> RFLOAT
			{
				const RFLOAT len = sqrt(vx * vx + vy * vy + vz * vz);
				if (len > (RFLOAT)0.)
					vz /= len;
				if (vz > (RFLOAT)1.) vz = (RFLOAT)1.;
				else if (vz < (RFLOAT)-1.) vz = (RFLOAT)-1.;
				return RAD2DEG(acos(vz));
			};

			const bool do_flip_tilt = (!do_auto_refine_local_searches && prior_psi_flip_ratio > -1.);
			RFLOAT sumprior = 0.;
			RFLOAT best_ang = 9999.;
			long int best_idir = -999;

			if ((sigma_rot > 0.) && (sigma_tilt > 0.))
			{
				const RFLOAT pr_a = DEG2RAD(prior_rot);
				const RFLOAT pr_b = DEG2RAD(prior_tilt);
				const RFLOAT pr_sb = sin(pr_b);
				const RFLOAT px = pr_sb * cos(pr_a);
				const RFLOAT py = pr_sb * sin(pr_a);
				const RFLOAT pz = cos(pr_b);
				const RFLOAT cut_rot = sigma_cutoff * sigma_rot;
				const RFLOAT cut_tilt = sigma_cutoff * sigma_tilt;

				for (long int idir = 0; idir < nr_dirs; idir++)
				{
					const RFLOAT ra = DEG2RAD(rot_angles[idir]);
					const RFLOAT rb = DEG2RAD(tilt_angles[idir]);
					const RFLOAT sb = sin(rb);
					const RFLOAT mx = sb * cos(ra);
					const RFLOAT my = sb * sin(ra);
					const RFLOAT mz = cos(rb);

					RFLOAT best_dot = px * mx + py * my + pz * mz;
					RFLOAT bx = mx, by = my, bz = mz;
					for (int j = 0; j < nr_sym; j++)
					{
						const RFLOAT *M = sym_mats[(size_t)j].m;
						const RFLOAT sx = M[0] * mx + M[1] * my + M[2] * mz;
						const RFLOAT sy = M[3] * mx + M[4] * my + M[5] * mz;
						const RFLOAT sz = M[6] * mx + M[7] * my + M[8] * mz;
						const RFLOAT d = px * sx + py * sy + pz * sz;
						if (d > best_dot) { best_dot = d; bx = sx; by = sy; bz = sz; }
					}

					if (do_flip_tilt)
					{
						// Euler_angles2direction(rot, 180 - tilt) == (sin(tilt)*cos(rot), sin(tilt)*sin(rot), -cos(tilt))
						const RFLOAT mz2 = -mz;
						RFLOAT best_dot2 = px * mx + py * my + pz * mz2;
						RFLOAT bx2 = mx, by2 = my, bz2 = mz2;
						for (int j = 0; j < nr_sym; j++)
						{
							const RFLOAT *M = sym_mats[(size_t)j].m;
							const RFLOAT sx = M[0] * mx + M[1] * my + M[2] * mz2;
							const RFLOAT sy = M[3] * mx + M[4] * my + M[5] * mz2;
							const RFLOAT sz = M[6] * mx + M[7] * my + M[8] * mz2;
							const RFLOAT d = px * sx + py * sy + pz * sz;
							if (d > best_dot2) { best_dot2 = d; bx2 = sx; by2 = sy; bz2 = sz; }
						}
						if (best_dot2 > best_dot) { best_dot = best_dot2; bx = bx2; by = by2; bz = bz2; }
					}

					RFLOAT sym_rot, sym_tilt;
					dir2angles(bx, by, bz, sym_rot, sym_tilt);
					RFLOAT diff_rot = ABS(sym_rot - prior_rot);
					if (diff_rot > 180.)
						diff_rot = ABS(diff_rot - 360.);

					bool is_rot_flipped = false;
					if (!do_auto_refine_local_searches && diff_rot > 90.)
					{
						diff_rot = ABS(diff_rot - 180.);
						is_rot_flipped = true;
					}

					RFLOAT diff_tilt = ABS(sym_tilt - prior_tilt);
					if (diff_tilt > 180.)
						diff_tilt = ABS(diff_tilt - 360.);
					const RFLOAT diffang = sqrt((diff_rot * diff_rot) + (diff_tilt * diff_tilt));
					if ((diff_rot < cut_rot) && (diff_tilt < cut_tilt))
					{
						RFLOAT prior = gaussian2D(diff_rot, diff_tilt, sigma_rot, sigma_tilt, 0.);
						if (!do_auto_refine_local_searches)
							prior *= is_rot_flipped ? prior_rot_flip_ratio : ((RFLOAT)1. - prior_rot_flip_ratio);
						pointer_dir_nonzeroprior.push_back((int)idir);
						directions_prior.push_back(prior);
						sumprior += prior;
					}
					if (diffang < best_ang)
					{
						best_idir = idir;
						best_ang = diffang;
					}
				}
			}
			else if (sigma_tilt > 0.)
			{
				const RFLOAT cut_tilt = sigma_cutoff * sigma_tilt;
				for (long int idir = 0; idir < nr_dirs; idir++)
				{
					const RFLOAT t_deg = tilt_angles[idir];
					RFLOAT diffang = ABS(t_deg - prior_tilt);
					if (diffang > 180.)
						diffang = ABS(diffang - 360.);
					RFLOAT best_diffang = diffang;

					if (nr_sym == 0)
					{
						if (do_flip_tilt)
						{
							const RFLOAT sym_tilt = (RFLOAT)180. - t_deg;
							diffang = ABS(sym_tilt - prior_tilt);
							if (diffang > 180.)
								diffang = ABS(diffang - 360.);
							if (diffang < best_diffang)
								best_diffang = diffang;
						}
					}
					else
					{
						const RFLOAT ra = DEG2RAD(rot_angles[idir]);
						const RFLOAT rb = DEG2RAD(t_deg);
						const RFLOAT sb = sin(rb);
						const RFLOAT mx = sb * cos(ra);
						const RFLOAT my = sb * sin(ra);
						const RFLOAT mz = cos(rb);
						for (int j = 0; j < nr_sym; j++)
						{
							const RFLOAT *M = sym_mats[(size_t)j].m;
							const RFLOAT sx = M[0] * mx + M[1] * my + M[2] * mz;
							const RFLOAT sy = M[3] * mx + M[4] * my + M[5] * mz;
							const RFLOAT sz = M[6] * mx + M[7] * my + M[8] * mz;
							const RFLOAT sym_tilt = dir2tilt(sx, sy, sz);
							diffang = ABS(sym_tilt - prior_tilt);
							if (diffang > 180.)
								diffang = ABS(diffang - 360.);
							if (diffang < best_diffang)
								best_diffang = diffang;
						}
						if (do_flip_tilt)
						{
							const RFLOAT sym_tilt0 = (RFLOAT)180. - t_deg;
							diffang = ABS(sym_tilt0 - prior_tilt);
							if (diffang > 180.)
								diffang = ABS(diffang - 360.);
							if (diffang < best_diffang)
								best_diffang = diffang;
							const RFLOAT mz2 = -mz;
							for (int j = 0; j < nr_sym; j++)
							{
								const RFLOAT *M = sym_mats[(size_t)j].m;
								const RFLOAT sx = M[0] * mx + M[1] * my + M[2] * mz2;
								const RFLOAT sy = M[3] * mx + M[4] * my + M[5] * mz2;
								const RFLOAT sz = M[6] * mx + M[7] * my + M[8] * mz2;
								const RFLOAT sym_tilt = dir2tilt(sx, sy, sz);
								diffang = ABS(sym_tilt - prior_tilt);
								if (diffang > 180.)
									diffang = ABS(diffang - 360.);
								if (diffang < best_diffang)
									best_diffang = diffang;
							}
						}
					}

					if (best_diffang < cut_tilt)
					{
						const RFLOAT prior = gaussian1D(best_diffang, sigma_tilt, 0.);
						pointer_dir_nonzeroprior.push_back((int)idir);
						directions_prior.push_back(prior);
						sumprior += prior;
					}
					if (best_diffang < best_ang)
					{
						best_idir = idir;
						best_ang = helix_bug_compat ? diffang : best_diffang;
					}
				}
			}
			else if (sigma_rot > 0.)
			{
				REPORT_ERROR("healpix_sampling.cpp::selectOrientationsWithNonZeroPriorProbabilityFor3DHelicalReconstruction() BUG: Rot but not tilt prior exists! It is not reasonable for 3D helical reconstruction!");
			}
			else
			{
				pointer_dir_nonzeroprior.reserve((size_t)nr_dirs);
				directions_prior.reserve((size_t)nr_dirs);
				for (long int idir = 0; idir < nr_dirs; idir++)
				{
					pointer_dir_nonzeroprior.push_back((int)idir);
					directions_prior.push_back(1.);
				}
				sumprior = (RFLOAT)nr_dirs;
			}

			for (long int idir = 0; idir < (long int)directions_prior.size(); idir++)
				directions_prior[idir] /= sumprior;
			sumprior_dbg = sumprior;

			if (directions_prior.size() == 0)
			{
				if (best_idir < 0)
					REPORT_ERROR("HealpixSampling::selectOrientationsWithNonZeroPriorProbability BUG: best_idir < 0");
				pointer_dir_nonzeroprior.push_back((int)best_idir);
				directions_prior.push_back(1.);
			}

			if (helix_opt == 2)
			{
				std::vector<int> ref_ptr;
				std::vector<RFLOAT> ref_prior;
				runStock3DHelicalDirLoop(ref_ptr, ref_prior);
				if (ref_ptr != pointer_dir_nonzeroprior)
					REPORT_ERROR("RELION_HELIX_OPT=2 self-check mismatch: selectOrientationsWithNonZeroPriorProbabilityFor3DHelicalReconstruction index set differs from Stock");
				RFLOAT max_diff = 0.;
				for (size_t k = 0; k < ref_prior.size(); k++)
				{
					const RFLOAT d = fabs(ref_prior[k] - directions_prior[k]);
					if (d > max_diff) max_diff = d;
				}
				const RFLOAT tol = (sizeof(RFLOAT) == sizeof(double)) ? (RFLOAT)1e-12 : (RFLOAT)1e-5;
				if (max_diff > tol)
				{
					std::ostringstream oss;
					oss << "RELION_HELIX_OPT=2 self-check mismatch: selectOrientationsWithNonZeroPriorProbabilityFor3DHelicalReconstruction prior max_diff=" << max_diff;
					REPORT_ERROR(oss.str());
				}
			}
		}

#ifdef  DEBUG_SAMPLING
		writeNonZeroPriorOrientationsToBild("orients_local.bild", prior_rot, prior_tilt, pointer_dir_nonzeroprior, "0 0 1", 0.023);
		std::cerr << " directions_prior.size()= " << directions_prior.size() << " pointer_dir_nonzeroprior.size()= " << pointer_dir_nonzeroprior.size() << std::endl;
		std::cerr << " sumprior= " << sumprior_dbg << std::endl;
		char c;
		std::cerr << "Written orients_local.bild for prior on angles ("<<prior_rot<<","<<prior_tilt<<") Press any key to continue.." << std::endl;
		std::cin >> c;
#endif

	}
	else
	{
		pointer_dir_nonzeroprior.push_back(0);
		directions_prior.push_back(1.);
	}

	// Psi-angles
	pointer_psi_nonzeroprior.clear();
	psi_prior.clear();

	RFLOAT sumprior = 0.;
	RFLOAT best_diff = 9999.;
	long int best_ipsi = -999;
	const bool helix_bug_compat_psi = relionHelixStockBugCompat();
	bool is_psi_flipped = false;
	for (long int ipsi = 0; ipsi < psi_angles.size(); ipsi++)
	{
		if (!helix_bug_compat_psi)
			is_psi_flipped = false;
		if (sigma_psi > 0.)
		{
			RFLOAT diffpsi = ABS(psi_angles[ipsi] - prior_psi);
			if (diffpsi > 180.)
				diffpsi = ABS(diffpsi - 360.);
			if (!do_auto_refine_local_searches)
			{
				if ( (prior_psi_flip_ratio > prior_psi_flip_ratio_thres_min) && (diffpsi > 90.))
				{
					diffpsi = ABS(diffpsi - 180.);
					is_psi_flipped = true;
				}
			}

			// Only consider differences within sigma_cutoff * sigma_psi
			if (diffpsi < sigma_cutoff * sigma_psi)
			{
				RFLOAT prior = gaussian1D(diffpsi, sigma_psi, 0.);
				if (!do_auto_refine_local_searches)
				{
					if (is_psi_flipped)
						prior *= prior_psi_flip_ratio;
					else
						prior *= (1. - prior_psi_flip_ratio);
				}
				pointer_psi_nonzeroprior.push_back(ipsi);
				psi_prior.push_back(prior);
				sumprior += prior;
#ifdef DEBUG_HELICAL_ORIENTATIONAL_SEARCH
				std::cout << "psi OK, diffang = " << diffpsi << std::endl;
				std::cout << " psi = " << psi_angles[ipsi] << std::endl;
#endif

				// TMP DEBUGGING
				if (prior == 0.)
				{
					std::cerr << " psi_angles[ipsi]= " << psi_angles[ipsi] << " prior_psi= " << prior_psi << std::endl;
					std::cerr << " diffpsi= " << diffpsi << " sigma_cutoff= " << sigma_cutoff << " sigma_psi= " << sigma_psi << std::endl;
					REPORT_ERROR("prior on psi is zero!");
				}

			}
			else
			{
#ifdef DEBUG_HELICAL_ORIENTATIONAL_SEARCH
				std::cout << "psi FAILED, diffang = " << diffpsi << std::endl;
				std::cout << " psi = " << psi_angles[ipsi] << std::endl;
#endif
			}
			// Keep track of the nearest sampling point
			if (diffpsi < best_diff)
			{
				best_ipsi = ipsi;
				best_diff = diffpsi;
			}
		}
		else
		{
			pointer_psi_nonzeroprior.push_back(ipsi);
			psi_prior.push_back(1.);
			sumprior += 1.;
		}
	}
	// Normalise the prior probability distribution to have sum 1 over all psi-angles
	for (long int ipsi = 0; ipsi < psi_prior.size(); ipsi++)
		psi_prior[ipsi] /= sumprior;

	// If there were no directions at all, just select the single nearest one:
	if (psi_prior.size() == 0)
	{
		if (best_ipsi < 0)
			REPORT_ERROR("HealpixSampling::selectOrientationsWithNonZeroPriorProbability BUG: best_ipsi < 0");
		pointer_psi_nonzeroprior.push_back(best_ipsi);
		psi_prior.push_back(1.);
	}

#ifdef  DEBUG_SAMPLING
	std::cerr << " psi_angles.size()= " << psi_angles.size() << " psi_step= " << psi_step << std::endl;
	std::cerr << " psi_prior.size()= " << psi_prior.size() << " pointer_psi_nonzeroprior.size()= " << pointer_psi_nonzeroprior.size() << " sumprior= " << sumprior << std::endl;
#endif

}

FileName HealpixSampling::symmetryGroup()
{
	return fn_sym;
}

long int HealpixSampling::getHealPixIndex(long int idir)
{
#ifdef DEBUG_CHECKSIZES
	if (idir >= directions_ipix.size())
	{
		std::cerr<< "idir= "<<idir<<" directions_ipix.size()= "<< directions_ipix.size() <<std::endl;
		REPORT_ERROR("idir >= directions_ipix.size()");
	}
#endif
	return directions_ipix[idir];
}

void HealpixSampling::checkDirection(RFLOAT &rot, RFLOAT &tilt)
{

	// The geometrical considerations about the symmetry below require that rot = [-180,180] and tilt [0,180]

	// The following was incorrect?!
	if (tilt < 0.)
	{
		tilt = -tilt;
		rot += 180.;
	}

	bool is_ok = false;
	while (!is_ok)
	{
		if (rot > 180.)
			rot -= 360.;
		else if (rot < -180.)
			rot += 360.;
		else
			is_ok = true;
	}

}

void HealpixSampling::getDirectionFromHealPix(long int ipix, RFLOAT &rot, RFLOAT &tilt)
{
    // this one always has to be double (also for SINGLE_PRECISION CALCULATIONS) for call to external library
    double zz, phi;
    healpix_base.pix2ang_z_phi(ipix, zz, phi);
    rot = RAD2DEG(phi);
    tilt = ACOSD(zz);

    // The geometrical considerations about the symmetry below require that rot = [-180,180] and tilt [0,180]
    checkDirection(rot, tilt);

}

RFLOAT HealpixSampling::getTranslationalSampling(int adaptive_oversampling)
{
	return offset_step / std::pow(2., adaptive_oversampling);
}

RFLOAT HealpixSampling::getHelicalTranslationalSampling(int adaptive_oversampling)
{
	return helical_offset_step / std::pow(2., adaptive_oversampling);
}

RFLOAT HealpixSampling::getAngularSampling(int adaptive_oversampling)
{
	if (is_3D)
	{
		int order =  healpix_order + adaptive_oversampling;
		return 360. / (6 * ROUND(std::pow(2., order)));
	}
	else
		return psi_step / std::pow(2., adaptive_oversampling);
}

long int HealpixSampling::NrDirections(int oversampling_order, const std::vector<int> *pointer_dir_nonzeroprior)
{
	long int mysize = (pointer_dir_nonzeroprior != NULL && (*pointer_dir_nonzeroprior).size() > 0) ?
			(*pointer_dir_nonzeroprior).size() : rot_angles.size();
	if (oversampling_order == 0)
		return mysize;
	else
		return ROUND(std::pow(2., oversampling_order * 2)) * mysize;
}

long int HealpixSampling::NrPsiSamplings(int oversampling_order, const std::vector<int> *pointer_psi_nonzeroprior)
{

	long int mysize = (pointer_psi_nonzeroprior != NULL && (*pointer_psi_nonzeroprior).size() > 0) ?
			(*pointer_psi_nonzeroprior).size() : psi_angles.size();
	if (oversampling_order == 0)
		return mysize;
	else
		return ROUND(std::pow(2., oversampling_order)) * mysize;
}

long int HealpixSampling::NrTranslationalSamplings(int oversampling_order)
{
	if (oversampling_order == 0)
		return translations_x.size();
	else
	{
		if (is_3d_trans)
			return ROUND(std::pow(2., oversampling_order * 3)) * translations_x.size();
		else
			return ROUND(std::pow(2., oversampling_order * 2)) * translations_x.size();
	}
}

long int HealpixSampling::NrSamplingPoints(int oversampling_order,
		const std::vector<int> *pointer_dir_nonzeroprior,
		const std::vector<int> *pointer_psi_nonzeroprior)
{
	return NrDirections(oversampling_order, pointer_dir_nonzeroprior) *
		   NrPsiSamplings(oversampling_order, pointer_psi_nonzeroprior) *
		   NrTranslationalSamplings(oversampling_order);
}

/* How often is each orientation oversampled? */
int HealpixSampling::oversamplingFactorOrientations(int oversampling_order)
{
	if (is_3D)
		return ROUND(std::pow(2., oversampling_order * 3));
	else
		return ROUND(std::pow(2., oversampling_order));
}

/* How often is each translation oversampled? */
int HealpixSampling::oversamplingFactorTranslations(int oversampling_order)
{
	if (is_3d_trans)
		return ROUND(std::pow(2., oversampling_order * 3));
	else
		return ROUND(std::pow(2., oversampling_order * 2));
}


void HealpixSampling::getDirection(long int idir, RFLOAT &rot, RFLOAT &tilt)
{
#ifdef DEBUG_CHECKSIZES
	if (idir >= rot_angles.size())
	{
		std::cerr<< "idir= "<<idir<<" rot_angles.size()= "<< rot_angles.size() <<std::endl;
		REPORT_ERROR("idir >= rot_angles.size()");
	}
#endif

	rot  = rot_angles[idir];
	tilt = tilt_angles[idir];
}

void HealpixSampling::getPsiAngle(long int ipsi, RFLOAT &psi)
{
#ifdef DEBUG_CHECKSIZES
	if (ipsi >= psi_angles.size())
	{
		std::cerr<< "ipsi= "<<ipsi<<" psi_angles.size()= "<< psi_angles.size() <<std::endl;
		REPORT_ERROR("ipsi >= psi_angles.size()");
	}
#endif
	psi = psi_angles[ipsi];
}

void HealpixSampling::getTranslationInPixel(long int itrans, RFLOAT my_pixel_size, RFLOAT &trans_x, RFLOAT &trans_y, RFLOAT &trans_z)
{
#ifdef DEBUG_CHECKSIZES
if (itrans >= translations_x.size())
{
	std::cerr<< "itrans= "<<itrans<<" translations_x.size()= "<< translations_x.size() <<std::endl;
	REPORT_ERROR("itrans >= translations_x.size()");
}
#endif
	trans_x = translations_x[itrans] / my_pixel_size;
	trans_y = translations_y[itrans] / my_pixel_size;
	if (is_3d_trans)
		trans_z = translations_z[itrans] / my_pixel_size;
}


long int HealpixSampling::getPositionSamplingPoint(int iclass, long int idir, long int ipsi, long int itrans)
{
	return iclass * rot_angles.size() * psi_angles.size() * translations_x.size()
		+ idir * psi_angles.size() * translations_x.size()
		+ ipsi * translations_x.size() + itrans;
}

long int HealpixSampling::getPositionOversampledSamplingPoint(long int ipos, int oversampling_order, int iover_rot, int iover_trans)
{
	if (oversampling_order == 0)
		return ipos;
	else
	{
		int nr_over_orient = oversamplingFactorOrientations(oversampling_order);
		int nr_over_trans = oversamplingFactorTranslations(oversampling_order);
		return ipos * nr_over_orient * nr_over_trans + nr_over_trans * iover_rot + iover_trans;
	}

}

void HealpixSampling::getTranslationsInPixel(long int itrans, int oversampling_order, RFLOAT my_pixel_size,
		std::vector<RFLOAT > &my_translations_x,
		std::vector<RFLOAT > &my_translations_y,
		std::vector<RFLOAT > &my_translations_z,
		bool do_helical_refine)
{

#ifdef DEBUG_CHECKSIZES
	if (itrans >= translations_x.size())
	{
		std::cerr<< "itrans= "<<itrans<<" translations_x.size()= "<< translations_x.size() <<std::endl;
		REPORT_ERROR("itrans >= translations_x.size()");
	}
#endif
	my_translations_x.clear();
	my_translations_y.clear();
	my_translations_z.clear();
	if (oversampling_order == 0)
	{
		my_translations_x.push_back(translations_x[itrans] / my_pixel_size);
		my_translations_y.push_back(translations_y[itrans] / my_pixel_size);
		if (is_3d_trans)
			my_translations_z.push_back(translations_z[itrans] / my_pixel_size);
	}
	else
	{
		int nr_oversamples = ROUND(std::pow(2., oversampling_order));
		// DEBUG
		if ( (nr_oversamples < 1) )
		{
			std::cerr << "oversampling_order= " << oversampling_order << " nr_oversamples= " << nr_oversamples << std::endl;
			REPORT_ERROR("HealpixSampling::getTranslations BUG %% 'nr_oversamples' should be a positive integer!");
		}

		// Helical refinement
		RFLOAT h_step = offset_step;
		if (do_helical_refine)
		{
			h_step = helical_offset_step;
		}
		if (h_step < 0.)
		{
			std::cerr << "helical_offset_step (h_step)= " << h_step << std::endl;
			REPORT_ERROR("HealpixSampling::getTranslations BUG %% 'helical_offset_step (h_step)' should be positive!");
		}

		const bool helix_bug_compat_3d = relionHelixStockBugCompat();
		RFLOAT over_xoff = 0., over_yoff = 0., over_zoff = 0.;
		for (int itrans_overx = 0; itrans_overx < nr_oversamples; itrans_overx++)
		{
			if ( do_helical_refine && (!is_3d_trans || helix_bug_compat_3d) ) // Helical reconstruction with 2D segments
				over_xoff = translations_x[itrans] - 0.5 * h_step + (0.5 + itrans_overx) * h_step / nr_oversamples;
			else
				over_xoff = translations_x[itrans] - 0.5 * offset_step + (0.5 + itrans_overx) * offset_step / nr_oversamples;
			for (int itrans_overy = 0; itrans_overy < nr_oversamples; itrans_overy++)
			{
				over_yoff = translations_y[itrans] - 0.5 * offset_step + (0.5 + itrans_overy) * offset_step / nr_oversamples;
				if (is_3d_trans)
				{
					for (int itrans_overz = 0; itrans_overz < nr_oversamples; itrans_overz++)
					{
						if (do_helical_refine && !helix_bug_compat_3d)
							over_zoff = translations_z[itrans] - 0.5 * h_step + (0.5 + itrans_overz) * h_step / nr_oversamples;
						else
							over_zoff = translations_z[itrans] - 0.5 * offset_step + (0.5 + itrans_overz) * offset_step / nr_oversamples;

						my_translations_x.push_back(over_xoff / my_pixel_size);
						my_translations_y.push_back(over_yoff / my_pixel_size);
						my_translations_z.push_back(over_zoff / my_pixel_size);
					}
				}
				else
				{
					my_translations_x.push_back(over_xoff / my_pixel_size);
					my_translations_y.push_back(over_yoff / my_pixel_size);
				}
			}
		}

		// This could rarely happen. Just in case all over-sampled xoff are excluded in helical refinement...
		// AVOID THIS BY CHOOSING AN INITIAL ANGULAR SAMPLING FINER THAN HALF OF THE TWIST !!!!!!
		if ( (do_helical_refine) && (my_translations_x.size() < 1) )
		{
			my_translations_x.push_back(translations_x[itrans] / my_pixel_size);
			my_translations_y.push_back(translations_y[itrans] / my_pixel_size);
			if (is_3d_trans)
				my_translations_z.push_back(translations_z[itrans] / my_pixel_size);
		}
	}

	if (ABS(random_perturbation) > 0.)
	{
		RFLOAT myperturb = random_perturbation * offset_step / my_pixel_size;
		// Oct31,2015 - Shaoda - TODO: Please consider this!!!
		RFLOAT myperturb_helical = random_perturbation * helical_offset_step / my_pixel_size;
		for (int iover = 0; iover < my_translations_x.size(); iover++)
		{
			// If doing helical refinement, DONT put perturbation onto translations along helical axis???
			if ( do_helical_refine ) // Helical reconstruction with 2D segments
				my_translations_x[iover] += myperturb_helical;
			else
				my_translations_x[iover] += myperturb;
			my_translations_y[iover] += myperturb;
			if (is_3d_trans)
			{
                my_translations_z[iover] += myperturb;
			}
		}
	}

}

void HealpixSampling::getOrientations(long int idir, long int ipsi, int oversampling_order,
		std::vector<RFLOAT > &my_rot, std::vector<RFLOAT > &my_tilt, std::vector<RFLOAT > &my_psi,
		std::vector<int> &pointer_dir_nonzeroprior, std::vector<RFLOAT> &directions_prior,
		std::vector<int> &pointer_psi_nonzeroprior, std::vector<RFLOAT> &psi_prior)
{
	my_rot.clear();
	my_tilt.clear();
	my_psi.clear();
	long int my_idir, my_ipsi;
	if (pointer_dir_nonzeroprior.size() > idir && pointer_psi_nonzeroprior.size() > ipsi)
	{
		// nonzeroprior vectors have been initialised, so use priors!
		my_idir = pointer_dir_nonzeroprior[idir];
		my_ipsi = pointer_psi_nonzeroprior[ipsi];
	}
	else
	{
		// no priors
		my_idir = idir;
		my_ipsi = ipsi;
	}

#ifdef DEBUG_CHECKSIZES
		if (my_idir >= rot_angles.size())
		{
			std::cerr<< "my_idir= "<<my_idir<<" rot_angles.size()= "<< rot_angles.size() <<std::endl;
			REPORT_ERROR("my_idir >= rot_angles.size()");
		}
		if (my_ipsi >= psi_angles.size())
		{
			std::cerr<< "my_ipsi= "<<my_ipsi<<" psi_angles.size()= "<< psi_angles.size() <<std::endl;
			REPORT_ERROR("my_ipsi >= psi_angles.size()");
		}
#endif

	if (oversampling_order == 0)
	{
		my_rot.push_back(rot_angles[my_idir]);
		my_tilt.push_back(tilt_angles[my_idir]);
		my_psi.push_back(psi_angles[my_ipsi]);
	}
	else if (!is_3D)
	{
		// for 2D sampling, only push back oversampled psi rotations
		pushbackOversampledPsiAngles(my_ipsi, oversampling_order, 0., 0., my_rot, my_tilt, my_psi);
	}
	else
	{
		// Wave 14A (D4b, adapted from moritztng/tt-cryo relion5-get-orient-fast):
		// Cache Healpix_Base per thread & oversampled order to avoid reconstructing it on every orientation.
		static const bool d4_get_orient_fast = []() {
			const char *e = std::getenv("RELION_GET_ORIENT_FAST");
			return !(e && *e && std::atoi(e) == 0);
		}();
		const int over_order = oversampling_order + healpix_order;
		Healpix_Base *hp_over_ptr = NULL;
		Healpix_Base local_hp_over;
		if (d4_get_orient_fast)
		{
			static thread_local int tl_over_order = -1;
			static thread_local Healpix_Base tl_hp_over(0, NEST);
			if (tl_over_order != over_order)
			{
				tl_hp_over = Healpix_Base(over_order, NEST);
				tl_over_order = over_order;
			}
			hp_over_ptr = &tl_hp_over;
		}
		else
		{
			local_hp_over = Healpix_Base(over_order, NEST);
			hp_over_ptr = &local_hp_over;
		}
		Healpix_Base &HealPixOver = *hp_over_ptr;
		int fact = HealPixOver.Nside()/healpix_base.Nside();
		int x, y, face;
		RFLOAT rot, tilt;
		// Get x, y and face for the original, coarse grid
		long int ipix = directions_ipix[my_idir];
		healpix_base.nest2xyf(ipix, x, y, face);
		// Loop over the oversampled Healpix pixels on the fine grid
		for (int j = fact * y; j < fact * (y+1); ++j)
		{
			for (int i = fact * x; i < fact * (x+1); ++i)
			{
				long int overpix = HealPixOver.xyf2nest(i, j, face);
                                // this one always has to be double (also for SINGLE_PRECISION CALCULATIONS) for call to external library
				double zz, phi;
				HealPixOver.pix2ang_z_phi(overpix, zz, phi);
				rot = RAD2DEG(phi);
				tilt = ACOSD(zz);

				// The geometrical considerations about the symmetry below require that rot = [-180,180] and tilt [0,180]
				checkDirection(rot, tilt);

				pushbackOversampledPsiAngles(my_ipsi, oversampling_order, rot, tilt, my_rot, my_tilt, my_psi);
			}
		}
	}


	// Random perturbation
	if (ABS(random_perturbation) > 0.)
	{
		static const bool d4_get_orient_fast = []() {
			const char *e = std::getenv("RELION_GET_ORIENT_FAST");
			return !(e && *e && std::atoi(e) == 0);
		}();
		RFLOAT myperturb = random_perturbation * getAngularSampling();
		if (is_3D && d4_get_orient_fast)
		{
			// Hoist R(myperturb) outside the loop and factor A(rot, tilt, psi) * R = Z(psi) * (A(rot, tilt, 0) * R),
			// computing B = A(rot, tilt, 0) * R once per distinct (rot, tilt) with gimbal-lock fallback.
			static thread_local RFLOAT tl_perturb = 0.;
			static thread_local bool tl_perturb_valid = false;
			static thread_local Matrix2D<RFLOAT> tl_R(3, 3);
			if (!tl_perturb_valid || tl_perturb != myperturb)
			{
				Euler_angles2matrix(myperturb, myperturb, myperturb, tl_R);
				tl_perturb = myperturb;
				tl_perturb_valid = true;
			}
			const Matrix2D<RFLOAT> &R = tl_R;

			Matrix2D<RFLOAT> B(3, 3), A(3, 3);
			RFLOAT prev_rot = 0., prev_tilt = 0.;
			RFLOAT rot_B = 0., tilt_B = 0., psi_B = 0.;
			bool have_B = false, gimbal_lock = false;

			for (size_t iover = 0; iover < my_rot.size(); iover++)
			{
				const RFLOAT r0 = my_rot[iover];
				const RFLOAT t0 = my_tilt[iover];
				const RFLOAT p0 = my_psi[iover];
				if (!have_B || r0 != prev_rot || t0 != prev_tilt)
				{
					prev_rot = r0;
					prev_tilt = t0;
					Euler_angles2matrix(r0, t0, (RFLOAT)0., A);
					B = A * R;
					gimbal_lock = (std::fabs((double)B(2, 2)) > 0.99999);
					if (!gimbal_lock)
						Euler_matrix2angles(B, rot_B, tilt_B, psi_B);
					have_B = true;
				}
				if (gimbal_lock)
				{
					Euler_angles2matrix(r0, t0, p0, A);
					A = A * R;
					Euler_matrix2angles(A, my_rot[iover], my_tilt[iover], my_psi[iover]);
				}
				else
				{
					my_rot[iover] = rot_B;
					my_tilt[iover] = tilt_B;
					RFLOAT p_out = psi_B + p0;
					// Wrap into (-180, 180] matching Euler_matrix2angles() convention
					p_out = std::fmod(p_out + (RFLOAT)180., (RFLOAT)360.);
					if (p_out <= (RFLOAT)0.) p_out += (RFLOAT)360.;
					p_out -= (RFLOAT)180.;
					my_psi[iover] = p_out;
				}
			}
		}
		else
		{
			for (size_t iover = 0; iover < my_rot.size(); iover++)
			{
				if (is_3D)
				{
					Matrix2D<RFLOAT> A(3,3), R(3,3);
					Euler_angles2matrix(my_rot[iover],
										my_tilt[iover],
										my_psi[iover],
										A);
					Euler_angles2matrix(myperturb, myperturb, myperturb, R);
					A = A * R;
					Euler_matrix2angles(A,
										my_rot[iover],
										my_tilt[iover],
										my_psi[iover]);
				}
				else
				{
					my_psi[iover] += myperturb;
				}
			}
		}
	}



}


void HealpixSampling::pushbackOversampledPsiAngles(long int ipsi, int oversampling_order,
		RFLOAT rot, RFLOAT tilt, std::vector<RFLOAT> &oversampled_rot,
		std::vector<RFLOAT> &oversampled_tilt, std::vector<RFLOAT> &oversampled_psi)
{

	if (oversampling_order == 0)
	{
		oversampled_rot.push_back(rot);
		oversampled_tilt.push_back(tilt);
		oversampled_psi.push_back(psi_angles[ipsi]);
	}
	else
	{
		int nr_ipsi_over = ROUND(std::pow(2., oversampling_order));
		for (int ipsi_over = 0; ipsi_over < nr_ipsi_over; ipsi_over++)
		{
			RFLOAT overpsi = psi_angles[ipsi] - 0.5 * psi_step + (0.5 + ipsi_over) * psi_step / nr_ipsi_over;
			oversampled_rot.push_back(rot);
			oversampled_tilt.push_back(tilt);
                        if (!is_3D && overpsi>180.)
                            overpsi-=360.;
                        oversampled_psi.push_back(overpsi);
		}
	}

}

/* Calculate an angular distance between two sets of Euler angles */
RFLOAT HealpixSampling::calculateAngularDistance(RFLOAT rot1, RFLOAT tilt1, RFLOAT psi1,
		RFLOAT rot2, RFLOAT tilt2, RFLOAT psi2)
{

	if (is_3D)
	{
		Matrix1D<RFLOAT>  direction1(3), direction1p(3), direction2(3);
		Euler_angles2direction(rot1, tilt1, direction1);
		Euler_angles2direction(rot2, tilt2, direction2);

		// Find the symmetry operation where the Distance based on Euler axes is minimal
		RFLOAT min_axes_dist = 3600.;
		RFLOAT rot2p, tilt2p, psi2p;
		Matrix2D<RFLOAT> E1, E2;
		Matrix1D<RFLOAT> v1, v2;
		for (int j = 0; j < R_repository.size(); j++)
		{

			Euler_apply_transf(L_repository[j], R_repository[j], rot2, tilt2, psi2, rot2p, tilt2p, psi2p);

			// Distance based on Euler axes
			Euler_angles2matrix(rot1, tilt1, psi1, E1);
			Euler_angles2matrix(rot2p, tilt2p, psi2p, E2);
			RFLOAT axes_dist = 0;
			for (int i = 0; i < 3; i++)
			{
				E1.getRow(i, v1);
				E2.getRow(i, v2);
				axes_dist += ACOSD(CLIP(dotProduct(v1, v2), -1., 1.));
			}
			axes_dist /= 3.;

			if (axes_dist < min_axes_dist)
				min_axes_dist = axes_dist;

		}// for all symmetry operations j

		return min_axes_dist;
	}
	else
	{
		RFLOAT diff = ABS(psi2 - psi1);
		return realWRAP(diff, 0., 360.);
	}
}

void HealpixSampling::writeBildFileOrientationalDistribution(MultidimArray<RFLOAT> &pdf_direction,
		FileName &fn_bild, RFLOAT R, RFLOAT offset,
		const Matrix2D<RFLOAT> *Aorient, const Matrix1D<RFLOAT> *Acom,
		RFLOAT Rmax_frac, RFLOAT width_frac)
{
	if (!is_3D)
		return;

	if (XSIZE(pdf_direction) != rot_angles.size())
	{
		std::cerr << " XSIZE(pdf_direction)= " << XSIZE(pdf_direction) << " rot_angles.size()= " << rot_angles.size() << std::endl;
		REPORT_ERROR("HealpixSampling::writeBildFileOrientationalDistribution XSIZE(pdf_direction) != rot_angles.size()!");
	}


	RFLOAT pdfmax, pdfmin, pdfmean, pdfsigma;
	pdf_direction.computeStats(pdfmean, pdfsigma, pdfmin, pdfmax);

	std::vector<char> io_buf(4ULL << 20);
	std::ofstream fh_bild;
	fh_bild.rdbuf()->pubsetbuf(io_buf.data(), (std::streamsize)io_buf.size());
    fh_bild.open(fn_bild.c_str(), std::ios::out);
    if (!fh_bild)
    	REPORT_ERROR("HealpixSampling::writeBildFileOrientationalDistribution: cannot open " + fn_bild);

    // 2 * PI * R = 360 degrees, 2*radius should cover angular sampling at width_frac=1
    const double width = (double)(width_frac * PI * R * (getAngularSampling() / 360.));

    // Hoist invariant body orientation matrix and COM offset outside loop
    double M[9] = {1., 0., 0., 0., 1., 0., 0., 0., 1.};
    if (Aorient != NULL)
    {
        Matrix2D<RFLOAT> A;
        rotation3DMatrix(-90., 'Y', A, false);
        Matrix2D<RFLOAT> Mrot = (*Aorient).transpose() * A;
        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 3; c++)
                M[r * 3 + c] = (double)Mrot(r, c);
    }
    const double ox = (Acom != NULL) ? (double)XX(*Acom) : 0.0;
    const double oy = (Acom != NULL) ? (double)YY(*Acom) : 0.0;
    const double oz = (Acom != NULL) ? (double)ZZ(*Acom) : 0.0;

    const size_t flush_thresh = (4ULL << 20);
    std::string out_buf;
    out_buf.reserve(std::min<size_t>(flush_thresh + 65536, 1ULL << 20));
    char line_buf[256];

    for (long int iang = 0; iang < (long int)rot_angles.size(); iang++)
    {
     	const RFLOAT pdf = DIRECT_A1D_ELEM(pdf_direction, iang);

     	// Don't make a cylinder for pdf==0
     	if (pdf > 0.)
     	{
			// Colour from blue to red according to deviations from sigma_pdf
			RFLOAT colscale = (pdf - pdfmean) / pdfsigma;
			colscale = XMIPP_MIN(colscale, 5.);
			colscale = XMIPP_MAX(colscale, -1.);
			colscale /= 6.;
			colscale += 1./6.; // colscale ranges from 0 (-5 sigma) to 1 (+5 sigma)

			// The length of the cylinder will depend on the pdf_direction
			const double Rp = (double)(R + Rmax_frac * R * pdf / pdfmax);

			const double rot_rad = DEG2RAD((double)rot_angles[iang]);
			const double tilt_rad = DEG2RAD((double)tilt_angles[iang]);
			const double st = sin(tilt_rad);
			double vx = st * cos(rot_rad);
			double vy = st * sin(rot_rad);
			double vz = cos(tilt_rad);

			if (Aorient != NULL)
			{
				const double nx = M[0] * vx + M[1] * vy + M[2] * vz;
				const double ny = M[3] * vx + M[4] * vy + M[5] * vz;
				const double nz = M[6] * vx + M[7] * vy + M[8] * vz;
				vx = nx; vy = ny; vz = nz;
			}

			// Don't include cylinders with zero length, as chimera will complain about that....
			if (ABS(((double)R - Rp) * vx) > 0.01 ||
				ABS(((double)R - Rp) * vy) > 0.01 ||
				ABS(((double)R - Rp) * vz) > 0.01)
			{
				const int n = snprintf(line_buf, sizeof(line_buf),
					".color %.6g 0 %.6g\n.cylinder %.6g %.6g %.6g %.6g %.6g %.6g %.6g\n",
					(double)colscale, 1.0 - (double)colscale,
					(double)R * vx + (double)offset + ox,
					(double)R * vy + (double)offset + oy,
					(double)R * vz + (double)offset + oz,
					Rp * vx + (double)offset + ox,
					Rp * vy + (double)offset + oy,
					Rp * vz + (double)offset + oz,
					width);
				if (n > 0)
					out_buf.append(line_buf, (size_t)std::min<int>(n, (int)sizeof(line_buf) - 1));

				if (out_buf.size() >= flush_thresh)
				{
					fh_bild.write(out_buf.data(), (std::streamsize)out_buf.size());
					out_buf.clear();
				}
			}
     	}
    }

    if (!out_buf.empty())
        fh_bild.write(out_buf.data(), (std::streamsize)out_buf.size());

    // Close and write file to disc
    fh_bild.close();

}


///////// PRIVATE STUFF

void HealpixSampling::removePointsOutsideLimitedTiltAngles()
{

    if (ABS(limit_tilt) < 90.)
    {
    	std::vector<RFLOAT> pruned_rot_angles;
    	std::vector<RFLOAT> pruned_tilt_angles;
		std::vector<int>               pruned_directions_ipix;
		pruned_rot_angles.clear();
		pruned_tilt_angles.clear();
		pruned_directions_ipix.clear();

		for (long int i = 0; i < tilt_angles.size(); i++)
		{
			RFLOAT tilt = tilt_angles[i];
			// Let tilt angle range from -90 to 90.
			if (tilt > 90.) tilt -= 180.;

			// Keep side views || keep top views
			if ( (limit_tilt > 0. && ABS(tilt) >= ABS(limit_tilt)) || (limit_tilt < 0. && ABS(tilt) <= ABS(limit_tilt)) )
			{
				pruned_rot_angles.push_back(rot_angles[i]);
				pruned_tilt_angles.push_back(tilt_angles[i]);
				pruned_directions_ipix.push_back(directions_ipix[i]);
			}
		}
		rot_angles = pruned_rot_angles;
		tilt_angles = pruned_tilt_angles;
		directions_ipix   = pruned_directions_ipix;
    }

}


// The way symmetry is handled was copied from Xmipp.
// The original disclaimer is copied below
/***************************************************************************
 *
 * Authors:     Roberto Marabini
 *
 * Unidad de  Bioinformatica of Centro Nacional de Biotecnologia , CSIC
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 2 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program; if not, write to the Free Software
 * Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA
 * 02111-1307  USA
 *
 *  All comments concerning this program package may be sent to the
 *  e-mail address 'xmipp@cnb.csic.es'
 ***************************************************************************/

void HealpixSampling::removeSymmetryEquivalentPoints(RFLOAT max_ang)
{
    // Maximum distance
    RFLOAT cos_max_ang = cos(DEG2RAD(max_ang));
    RFLOAT my_dotProduct;
    Matrix1D<RFLOAT>  direction(3), direction1(3);
    std::vector<Matrix1D<RFLOAT> > directions_vector;

    // Calculate all vectors and fill directions_vector
    for (long int i = 0; i < rot_angles.size(); i++)
    {
    	Euler_angles2direction(rot_angles[i], tilt_angles[i], direction);
    	directions_vector.push_back(direction);
    }

    // First call to conventional remove_redundant_points
    removeSymmetryEquivalentPointsGeometric(pgGroup, pgOrder, directions_vector);

#ifdef  DEBUG_SAMPLING
    writeAllOrientationsToBild("orients_sym0.bild", "0 1 0", 0.021);
#endif

	// Only correct the seams (i.e. the borders of the asymmetric units) for small numbers of directions
    // For large numbers, the sampling is very fine and the probability distributions are probably delta functions anyway
    // Large numbers take long times to calculate...
    // Only a small fraction of the points at the border of the AU is thrown away anyway...
    if (rot_angles.size() < 4000)
    {
    	// Create no_redundant vectors
		std::vector <Matrix1D<RFLOAT> > no_redundant_directions_vector;
		std::vector <RFLOAT> no_redundant_rot_angles;
		std::vector <RFLOAT> no_redundant_tilt_angles;
		std::vector <int> no_redundant_directions_ipix;

		// Then check all points versus each other
		for (long int i = 0; i < rot_angles.size(); i++)
		{

			direction1=directions_vector[i];
			bool uniq = true;

			//for (long int k = 0; k < no_redundant_directions_vector.size(); k++)
			// i is probably closer to latest additions: loop backwards over k....
			for (long int k = no_redundant_directions_vector.size() -1; k >= 0; k--)
			{
				for (int j = 0; j < R_repository.size(); j++)
				{
					direction =  L_repository[j] *
						(no_redundant_directions_vector[k].transpose() *
						 R_repository[j]).transpose();
					//Calculate distance
					my_dotProduct = dotProduct(direction,direction1);
					if (my_dotProduct > cos_max_ang)
					{
						uniq = false;
						break;
					}
				}// for j
				if (!uniq) break;
			} // for k

			if (uniq)
			{
				no_redundant_directions_vector.push_back(directions_vector[i]);
				no_redundant_rot_angles.push_back(rot_angles[i]);
				no_redundant_tilt_angles.push_back(tilt_angles[i]);
				no_redundant_directions_ipix.push_back(directions_ipix[i]);
			}
		} // for i

		// Now overwrite the rot/tilt_angles and directions_vectors with their no_redundant counterparts
		rot_angles = no_redundant_rot_angles;
		tilt_angles = no_redundant_tilt_angles;
		directions_ipix = no_redundant_directions_ipix;
    }
}

void HealpixSampling::removeSymmetryEquivalentPointsGeometric(const int symmetry,
        int sym_order, std::vector <Matrix1D<RFLOAT> >  &directions_vector)
{
    Matrix2D<RFLOAT>  L(4, 4), R(4, 4);
    Matrix2D<RFLOAT>  aux(3, 3);
    Matrix1D<RFLOAT>  row1(3), row2(3), row(3);

    std::vector <Matrix1D<RFLOAT> > no_redundant_directions_vector;
    std::vector <RFLOAT> no_redundant_rot_angles;
    std::vector <RFLOAT> no_redundant_tilt_angles;
    std::vector <int> no_redundant_directions_ipix;

    RFLOAT my_dotProduct;
    if (symmetry == pg_CN)
    {//OK
        for (long int i = 0; i < rot_angles.size(); i++)
        {
            if (rot_angles[i] >= (-180. / sym_order) &&
                rot_angles[i] <= (180. / sym_order))
            {
                no_redundant_rot_angles.push_back(rot_angles[i]);
                no_redundant_tilt_angles.push_back(tilt_angles[i]);
                no_redundant_directions_vector.push_back(directions_vector[i]);
                no_redundant_directions_ipix.push_back(directions_ipix[i]);
            }
        }// for i
    }
    else if (symmetry == pg_CI  ||
             symmetry == pg_CS )
    {//OK
        for (long int i = 0; i < rot_angles.size(); i++)
        {
            if (tilt_angles[i] <= 90)
            {
                no_redundant_rot_angles.push_back(rot_angles[i]);
                no_redundant_tilt_angles.push_back(tilt_angles[i]);
                no_redundant_directions_vector.push_back(directions_vector[i]);
                no_redundant_directions_ipix.push_back(directions_ipix[i]);
            }
        }// for i
    }
    else if (symmetry  == pg_CNV )
    {//OK
        for (long int i = 0; i < rot_angles.size(); i++)
        {
            if (rot_angles[i] >=    0. / sym_order &&
                rot_angles[i] <=  180. / sym_order)
            {
                no_redundant_rot_angles.push_back(rot_angles[i]);
                no_redundant_tilt_angles.push_back(tilt_angles[i]);
                no_redundant_directions_vector.push_back(directions_vector[i]);
                no_redundant_directions_ipix.push_back(directions_ipix[i]);
            }
        }// for i
    }
    else if (symmetry  == pg_CNH )
    {//OK
        for (long int i = 0; i < rot_angles.size(); i++)
        {
            if (rot_angles[i] >= -180. / sym_order &&
                rot_angles[i] <=  180. / sym_order &&
                tilt_angles[i] <=    90.
               )
            {
                no_redundant_rot_angles.push_back(rot_angles[i]);
                no_redundant_tilt_angles.push_back(tilt_angles[i]);
                no_redundant_directions_vector.push_back(directions_vector[i]);
                no_redundant_directions_ipix.push_back(directions_ipix[i]);
            }
        }// for i
    }
    else if (symmetry  == pg_SN )
    {//OK
        for (long int i = 0; i < rot_angles.size(); i++)
        {
            if (rot_angles[i] >= -180.*2. / sym_order &&
                rot_angles[i] <=  180.*2. / sym_order &&
                tilt_angles[i] <=    90.
               )
            {
                no_redundant_rot_angles.push_back(rot_angles[i]);
                no_redundant_tilt_angles.push_back(tilt_angles[i]);
                no_redundant_directions_vector.push_back(directions_vector[i]);
                no_redundant_directions_ipix.push_back(directions_ipix[i]);
            }
        }// for i
    }
    else if (symmetry  == pg_DN )
    {
        for (long int i = 0; i < rot_angles.size(); i++)
        {
            if (sym_order == 1)
            {
            	// D1 is special!
            	if (tilt_angles[i] <=    90.)
				{
					no_redundant_rot_angles.push_back(rot_angles[i]);
					no_redundant_tilt_angles.push_back(tilt_angles[i]);
					no_redundant_directions_vector.push_back(directions_vector[i]);
					no_redundant_directions_ipix.push_back(directions_ipix[i]);
				}
            }
            else
            {

				if (rot_angles[i] >= -180. / (sym_order) + 90. &&
					rot_angles[i] <=  180. / (sym_order) + 90. &&
					tilt_angles[i] <=    90.
				   )
				{
					no_redundant_rot_angles.push_back(rot_angles[i]);
					no_redundant_tilt_angles.push_back(tilt_angles[i]);
					no_redundant_directions_vector.push_back(directions_vector[i]);
					no_redundant_directions_ipix.push_back(directions_ipix[i]);
				}
            }
        }// for i
    }
    else if (symmetry  == pg_DNV )
    {
        for (long int i = 0; i < rot_angles.size(); i++)
        {
            if (rot_angles[i] >=   90.  &&
                rot_angles[i] <=  180. / (sym_order) + 90. &&
                tilt_angles[i] <=    90.
               )
            {
                no_redundant_rot_angles.push_back(rot_angles[i]);
                no_redundant_tilt_angles.push_back(tilt_angles[i]);
                no_redundant_directions_vector.push_back(directions_vector[i]);
                no_redundant_directions_ipix.push_back(directions_ipix[i]);
            }
        }// for i
    }
    else if (symmetry  == pg_DNH )
    {
        for (long int i = 0; i < rot_angles.size(); i++)
        {
            if (rot_angles[i] >=   90. &&
                rot_angles[i] <=  180. / (sym_order) + 90. &&
                tilt_angles[i] <=   90.
               )
            {
                no_redundant_rot_angles.push_back(rot_angles[i]);
                no_redundant_tilt_angles.push_back(tilt_angles[i]);
                no_redundant_directions_vector.push_back(directions_vector[i]);
                no_redundant_directions_ipix.push_back(directions_ipix[i]);
            }
        }// for i
    }
    else if (symmetry  == pg_T )
    {//OK
        Matrix1D<RFLOAT>  _3_fold_axis_1_by_3_fold_axis_2(3);
        _3_fold_axis_1_by_3_fold_axis_2 = vectorR3(-0.942809, 0., 0.);
        _3_fold_axis_1_by_3_fold_axis_2.selfNormalize();
        Matrix1D<RFLOAT>  _3_fold_axis_2_by_3_fold_axis_3(3);
        _3_fold_axis_2_by_3_fold_axis_3 = vectorR3(0.471405, 0.272165, 0.7698);
        _3_fold_axis_2_by_3_fold_axis_3.selfNormalize();
        Matrix1D<RFLOAT>  _3_fold_axis_3_by_3_fold_axis_1(3);
        _3_fold_axis_3_by_3_fold_axis_1 = vectorR3(0.471404, 0.816497, 0.);
        _3_fold_axis_3_by_3_fold_axis_1.selfNormalize();
        for (long int i = 0; i < rot_angles.size(); i++)
        {
            if (rot_angles[i] >=     90. &&
                rot_angles[i] <=   150. ||
                rot_angles[i] ==     0
               )
                if (
                    dotProduct(directions_vector[i], _3_fold_axis_1_by_3_fold_axis_2) >= 0 &&
                    dotProduct(directions_vector[i], _3_fold_axis_2_by_3_fold_axis_3) >= 0 &&
                    dotProduct(directions_vector[i], _3_fold_axis_3_by_3_fold_axis_1) >= 0
                )
                {
                	no_redundant_rot_angles.push_back(rot_angles[i]);
                	no_redundant_tilt_angles.push_back(tilt_angles[i]);
                    no_redundant_directions_vector.push_back(directions_vector[i]);
                    no_redundant_directions_ipix.push_back(directions_ipix[i]);
                }
        }// for i
    }
    else if (symmetry  == pg_TD )
    {//OK
        Matrix1D<RFLOAT>  _2_fold_axis_1_by_3_fold_axis_2(3);
        _2_fold_axis_1_by_3_fold_axis_2 = vectorR3(-0.942809, 0., 0.);
        _2_fold_axis_1_by_3_fold_axis_2.selfNormalize();
        Matrix1D<RFLOAT>  _3_fold_axis_2_by_3_fold_axis_5(3);
        _3_fold_axis_2_by_3_fold_axis_5 = vectorR3(0.471405, 0.272165, 0.7698);
        _3_fold_axis_2_by_3_fold_axis_5.selfNormalize();
        Matrix1D<RFLOAT>  _3_fold_axis_5_by_2_fold_axis_1(3);
        _3_fold_axis_5_by_2_fold_axis_1 = vectorR3(0., 0.471405, -0.666667);
        _3_fold_axis_5_by_2_fold_axis_1.selfNormalize();
        for (long int i = 0; i < rot_angles.size(); i++)
        {
//           if ( rot_angles[i]>=     120. &&
//                 rot_angles[i]<=   150. ||
//                 rot_angles[i]==     0
//              )
            if (
                dotProduct(directions_vector[i], _2_fold_axis_1_by_3_fold_axis_2) >= 0 &&
                dotProduct(directions_vector[i], _3_fold_axis_2_by_3_fold_axis_5) >= 0 &&
                dotProduct(directions_vector[i], _3_fold_axis_5_by_2_fold_axis_1) >= 0
            )
            {
                no_redundant_rot_angles.push_back(rot_angles[i]);
                no_redundant_tilt_angles.push_back(tilt_angles[i]);
                no_redundant_directions_vector.push_back(directions_vector[i]);
                no_redundant_directions_ipix.push_back(directions_ipix[i]);
            }
        }// for i
    }
    else if (symmetry  == pg_TH )
    {//OK
        Matrix1D<RFLOAT>  _3_fold_axis_1_by_2_fold_axis_1(3);
        _3_fold_axis_1_by_2_fold_axis_1 = vectorR3(-0.816496, 0., 0.);
        _3_fold_axis_1_by_2_fold_axis_1.selfNormalize();
        Matrix1D<RFLOAT>  _2_fold_axis_1_by_2_fold_axis_2(3);
        _2_fold_axis_1_by_2_fold_axis_2 = vectorR3(0.707107, 0.408248, -0.57735);
        _2_fold_axis_1_by_2_fold_axis_2.selfNormalize();
        Matrix1D<RFLOAT>  _2_fold_axis_2_by_3_fold_axis_1(3);
        _2_fold_axis_2_by_3_fold_axis_1 = vectorR3(-0.408248, -0.707107, 0.);
        _2_fold_axis_2_by_3_fold_axis_1.selfNormalize();
        for (long int i = 0; i < rot_angles.size(); i++)
        {
//           if ( rot_angles[i]>=     120. &&
//                 rot_angles[i]<=   150. ||
//                 rot_angles[i]==     0
//              )
            if (
                dotProduct(directions_vector[i], _3_fold_axis_1_by_2_fold_axis_1) >= 0 &&
                dotProduct(directions_vector[i], _2_fold_axis_1_by_2_fold_axis_2) >= 0 &&
                dotProduct(directions_vector[i], _2_fold_axis_2_by_3_fold_axis_1) >= 0
            )
            {
                no_redundant_rot_angles.push_back(rot_angles[i]);
                no_redundant_tilt_angles.push_back(tilt_angles[i]);
                no_redundant_directions_vector.push_back(directions_vector[i]);
                no_redundant_directions_ipix.push_back(directions_ipix[i]);
            }
        }// for i
    }
    else if (symmetry  == pg_O )
    {//OK
        Matrix1D<RFLOAT>  _3_fold_axis_1_by_3_fold_axis_2(3);
        _3_fold_axis_1_by_3_fold_axis_2 = vectorR3(0., -1., 1.);
        _3_fold_axis_1_by_3_fold_axis_2.selfNormalize();
        Matrix1D<RFLOAT>  _3_fold_axis_2_by_4_fold_axis(3);
        _3_fold_axis_2_by_4_fold_axis = vectorR3(1., 1., 0.);
        _3_fold_axis_2_by_4_fold_axis.selfNormalize();
        Matrix1D<RFLOAT>  _4_fold_axis_by_3_fold_axis_1(3);
        _4_fold_axis_by_3_fold_axis_1 = vectorR3(-1., 1., 0.);
        _4_fold_axis_by_3_fold_axis_1.selfNormalize();
        for (long int i = 0; i < rot_angles.size(); i++)
        {
            if ((rot_angles[i] >=   45. &&
                 rot_angles[i] <=  135. &&
                 tilt_angles[i] <=  90.) ||
                rot_angles[i] ==  0.
               )
                if (
                    dotProduct(directions_vector[i], _3_fold_axis_1_by_3_fold_axis_2) >= 0 &&
                    dotProduct(directions_vector[i], _3_fold_axis_2_by_4_fold_axis) >= 0 &&
                    dotProduct(directions_vector[i], _4_fold_axis_by_3_fold_axis_1) >= 0
                )
                {
                	no_redundant_rot_angles.push_back(rot_angles[i]);
                	no_redundant_tilt_angles.push_back(tilt_angles[i]);
                    no_redundant_directions_vector.push_back(directions_vector[i]);
                    no_redundant_directions_ipix.push_back(directions_ipix[i]);
                }
        }// for i
    }
    else if (symmetry  == pg_OH )
    {//OK
        Matrix1D<RFLOAT>  _3_fold_axis_1_by_3_fold_axis_2(3);
        _3_fold_axis_1_by_3_fold_axis_2 = vectorR3(0., -1., 1.);
        _3_fold_axis_1_by_3_fold_axis_2.selfNormalize();
        Matrix1D<RFLOAT>  _3_fold_axis_2_by_4_fold_axis(3);
        _3_fold_axis_2_by_4_fold_axis = vectorR3(1., 1., 0.);
        _3_fold_axis_2_by_4_fold_axis.selfNormalize();
        Matrix1D<RFLOAT>  _4_fold_axis_by_3_fold_axis_1(3);
        _4_fold_axis_by_3_fold_axis_1 = vectorR3(-1., 1., 0.);
        _4_fold_axis_by_3_fold_axis_1.selfNormalize();
        for (long int i = 0; i < rot_angles.size(); i++)
        {
            if (rot_angles[i] >=   90. &&
                rot_angles[i] <=  135. &&
                tilt_angles[i] <=  90.)
                if (
                    dotProduct(directions_vector[i], _3_fold_axis_1_by_3_fold_axis_2) >= 0 &&
                    dotProduct(directions_vector[i], _3_fold_axis_2_by_4_fold_axis) >= 0 &&
                    dotProduct(directions_vector[i], _4_fold_axis_by_3_fold_axis_1) >= 0
                )
                {
                	no_redundant_rot_angles.push_back(rot_angles[i]);
                	no_redundant_tilt_angles.push_back(tilt_angles[i]);
                    no_redundant_directions_vector.push_back(directions_vector[i]);
                    no_redundant_directions_ipix.push_back(directions_ipix[i]);
                }
        }// for i
    }
    else if (symmetry  == pg_I || symmetry  == pg_I2)
    {//OK
        Matrix1D<RFLOAT>  _5_fold_axis_1_by_5_fold_axis_2(3);
        _5_fold_axis_1_by_5_fold_axis_2 = vectorR3(0., 1., 0.);
        _5_fold_axis_1_by_5_fold_axis_2.selfNormalize();
        Matrix1D<RFLOAT>  _5_fold_axis_2_by_3_fold_axis(3);
        _5_fold_axis_2_by_3_fold_axis = vectorR3(-0.4999999839058737,
                                                 -0.8090170074556163,
                                                  0.3090169861701543);
        _5_fold_axis_2_by_3_fold_axis.selfNormalize();
        Matrix1D<RFLOAT>  _3_fold_axis_by_5_fold_axis_1(3);
        _3_fold_axis_by_5_fold_axis_1 = vectorR3(0.4999999839058737,
                                                -0.8090170074556163,
                                                 0.3090169861701543);
        _3_fold_axis_by_5_fold_axis_1.selfNormalize();
        for (long int i = 0; i < rot_angles.size(); i++)
        {
            if (
                    dotProduct(directions_vector[i], _5_fold_axis_1_by_5_fold_axis_2) >= 0 &&
                    dotProduct(directions_vector[i], _5_fold_axis_2_by_3_fold_axis) >= 0 &&
                    dotProduct(directions_vector[i], _3_fold_axis_by_5_fold_axis_1) >= 0
               )
                {
					no_redundant_rot_angles.push_back(rot_angles[i]);
					no_redundant_tilt_angles.push_back(tilt_angles[i]);
                    no_redundant_directions_vector.push_back(directions_vector[i]);
                    no_redundant_directions_ipix.push_back(directions_ipix[i]);
                }
        }// for i
    }
    else if (symmetry  == pg_I1)
    {//OK
        Matrix2D<RFLOAT>  A(3, 3);
	    Euler_angles2matrix(0, 90, 0, A);
        Matrix1D<RFLOAT>  _5_fold_axis_1_by_5_fold_axis_2(3);
        _5_fold_axis_1_by_5_fold_axis_2 = A * vectorR3(0., 1., 0.);
        _5_fold_axis_1_by_5_fold_axis_2.selfNormalize();
        Matrix1D<RFLOAT>  _5_fold_axis_2_by_3_fold_axis(3);
        _5_fold_axis_2_by_3_fold_axis = A * vectorR3(-0.4999999839058737,
                                                 -0.8090170074556163,
                                                  0.3090169861701543);
        _5_fold_axis_2_by_3_fold_axis.selfNormalize();
        Matrix1D<RFLOAT>  _3_fold_axis_by_5_fold_axis_1(3);
        _3_fold_axis_by_5_fold_axis_1 = A * vectorR3(0.4999999839058737,
                                                -0.8090170074556163,
                                                 0.3090169861701543);
        _3_fold_axis_by_5_fold_axis_1.selfNormalize();

        for (long int i = 0; i < rot_angles.size(); i++)
        {
            if (
                    dotProduct(directions_vector[i], _5_fold_axis_1_by_5_fold_axis_2) >= 0 &&
                    dotProduct(directions_vector[i], _5_fold_axis_2_by_3_fold_axis) >= 0 &&
                    dotProduct(directions_vector[i], _3_fold_axis_by_5_fold_axis_1) >= 0
            )
            {
                no_redundant_rot_angles.push_back(rot_angles[i]);
                no_redundant_tilt_angles.push_back(tilt_angles[i]);
                no_redundant_directions_vector.push_back(directions_vector[i]);
                no_redundant_directions_ipix.push_back(directions_ipix[i]);
            }
        }// for i
    }
    else if (symmetry  == pg_I3)
    {//OK
        Matrix2D<RFLOAT>  A(3, 3);
	    Euler_angles2matrix(0,31.7174745559,0, A);
        Matrix1D<RFLOAT>  _5_fold_axis_1_by_5_fold_axis_2(3);
        _5_fold_axis_1_by_5_fold_axis_2 = A * vectorR3(0., 1., 0.);
        _5_fold_axis_1_by_5_fold_axis_2.selfNormalize();
        Matrix1D<RFLOAT>  _5_fold_axis_2_by_3_fold_axis(3);
        _5_fold_axis_2_by_3_fold_axis = A * vectorR3(-0.4999999839058737,
                                                 -0.8090170074556163,
                                                  0.3090169861701543);
        _5_fold_axis_2_by_3_fold_axis.selfNormalize();
        Matrix1D<RFLOAT>  _3_fold_axis_by_5_fold_axis_1(3);
        _3_fold_axis_by_5_fold_axis_1 = A * vectorR3(0.4999999839058737,
                                                -0.8090170074556163,
                                                 0.3090169861701543);
        _3_fold_axis_by_5_fold_axis_1.selfNormalize();

        for (long int i = 0; i < rot_angles.size(); i++)
        {
            if (
                    dotProduct(directions_vector[i], _5_fold_axis_1_by_5_fold_axis_2) >= 0 &&
                    dotProduct(directions_vector[i], _5_fold_axis_2_by_3_fold_axis) >= 0 &&
                    dotProduct(directions_vector[i], _3_fold_axis_by_5_fold_axis_1) >= 0
            )
            {
                no_redundant_rot_angles.push_back(rot_angles[i]);
                no_redundant_tilt_angles.push_back(tilt_angles[i]);
                no_redundant_directions_vector.push_back(directions_vector[i]);
                no_redundant_directions_ipix.push_back(directions_ipix[i]);
            }
        }// for i
    }
    else if (symmetry  == pg_I4)
    {//OK
        Matrix2D<RFLOAT>  A(3, 3);
	    Euler_angles2matrix(0,-31.7174745559,0, A);
        Matrix1D<RFLOAT>  _5_fold_axis_1_by_5_fold_axis_2(3);
        _5_fold_axis_1_by_5_fold_axis_2 = A * vectorR3(0., 0., 1.);
        _5_fold_axis_1_by_5_fold_axis_2.selfNormalize();
        Matrix1D<RFLOAT>  _5_fold_axis_2_by_3_fold_axis(3);
        _5_fold_axis_2_by_3_fold_axis = A * vectorR3(0.187592467856686,
                                        -0.303530987314591,
                                        -0.491123477863004);
        _5_fold_axis_2_by_3_fold_axis.selfNormalize();
        Matrix1D<RFLOAT>  _3_fold_axis_by_5_fold_axis_1(3);
        _3_fold_axis_by_5_fold_axis_1 = A * vectorR3(0.187592467856686,
                                        0.303530987314591,
                                        -0.491123477863004);
        _3_fold_axis_by_5_fold_axis_1.selfNormalize();

        for (long int i = 0; i < rot_angles.size(); i++)
        {
            if (
                dotProduct(directions_vector[i],
		           _5_fold_axis_2_by_3_fold_axis)   <= 0 &&
                dotProduct(directions_vector[i],
		           _3_fold_axis_by_5_fold_axis_1)   <= 0 &&
		dotProduct(directions_vector[i],
		           _5_fold_axis_1_by_5_fold_axis_2) <= 0
            )
            {
                no_redundant_rot_angles.push_back(rot_angles[i]);
                no_redundant_tilt_angles.push_back(tilt_angles[i]);
                no_redundant_directions_vector.push_back(directions_vector[i]);
                no_redundant_directions_ipix.push_back(directions_ipix[i]);
            }
        }// for i
    }
    else if (symmetry  == pg_I5)
    {//OK
        std::cerr << "ERROR: Symmetry pg_I5 not implemented" << std::endl;
        exit(0);
    }
    else if (symmetry  == pg_IH || symmetry  == pg_I2H)
    {//OK
        Matrix1D<RFLOAT>  _5_fold_axis_1_by_5_fold_axis_2(3);
        _5_fold_axis_1_by_5_fold_axis_2 = vectorR3(0., 1., 0.);
        _5_fold_axis_1_by_5_fold_axis_2.selfNormalize();
        Matrix1D<RFLOAT>  _5_fold_axis_2_by_3_fold_axis(3);
        _5_fold_axis_2_by_3_fold_axis = vectorR3(-0.4999999839058737,
                                                 -0.8090170074556163,
                                                  0.3090169861701543);
        _5_fold_axis_2_by_3_fold_axis.selfNormalize();
        Matrix1D<RFLOAT>  _3_fold_axis_by_5_fold_axis_1(3);
        _3_fold_axis_by_5_fold_axis_1 = vectorR3(0.4999999839058737,
                                                -0.8090170074556163,
                                                 0.3090169861701543);
        _3_fold_axis_by_5_fold_axis_1.selfNormalize();
        Matrix1D<RFLOAT>  _3_fold_axis_by_2_fold_axis(3);
        _3_fold_axis_by_2_fold_axis =  vectorR3(1.,0.,0.);
        _3_fold_axis_by_2_fold_axis.selfNormalize();
        for (long int i = 0; i < rot_angles.size(); i++)
        {
            if (
                    dotProduct(directions_vector[i], _5_fold_axis_1_by_5_fold_axis_2) >= 0 &&
                    dotProduct(directions_vector[i], _5_fold_axis_2_by_3_fold_axis) >= 0 &&
                    dotProduct(directions_vector[i], _3_fold_axis_by_2_fold_axis) >= 0
               )
                {
					no_redundant_rot_angles.push_back(rot_angles[i]);
					no_redundant_tilt_angles.push_back(tilt_angles[i]);
                    no_redundant_directions_vector.push_back(directions_vector[i]);
                    no_redundant_directions_ipix.push_back(directions_ipix[i]);
                }
        }// for i
    }
    else if (symmetry  == pg_I1H)
    {//OK
        Matrix2D<RFLOAT>  A(3, 3);
	    Euler_angles2matrix(0, 90, 0, A);
        Matrix1D<RFLOAT>  _5_fold_axis_1_by_5_fold_axis_2(3);
        _5_fold_axis_1_by_5_fold_axis_2 = A * vectorR3(0., 1., 0.);
        _5_fold_axis_1_by_5_fold_axis_2.selfNormalize();
        Matrix1D<RFLOAT>  _5_fold_axis_2_by_3_fold_axis(3);
        _5_fold_axis_2_by_3_fold_axis = A * vectorR3(-0.4999999839058737,
                                                 -0.8090170074556163,
                                                  0.3090169861701543);
        _5_fold_axis_2_by_3_fold_axis.selfNormalize();
        Matrix1D<RFLOAT>  _3_fold_axis_by_5_fold_axis_1(3);
        _3_fold_axis_by_5_fold_axis_1 = A * vectorR3(0.4999999839058737,
                                                -0.8090170074556163,
                                                 0.3090169861701543);
        _3_fold_axis_by_5_fold_axis_1.selfNormalize();
        Matrix1D<RFLOAT>  _3_fold_axis_by_2_fold_axis(3);
        _3_fold_axis_by_2_fold_axis =  A * vectorR3(1.,0.,0.);
        _3_fold_axis_by_2_fold_axis.selfNormalize();
        for (long int i = 0; i < rot_angles.size(); i++)
        {
            if (
                    dotProduct(directions_vector[i], _5_fold_axis_1_by_5_fold_axis_2) >= 0 &&
                    dotProduct(directions_vector[i], _5_fold_axis_2_by_3_fold_axis) >= 0 &&
                    dotProduct(directions_vector[i], _3_fold_axis_by_2_fold_axis) >= 0
               )
                {
					no_redundant_rot_angles.push_back(rot_angles[i]);
					no_redundant_tilt_angles.push_back(tilt_angles[i]);
                    no_redundant_directions_vector.push_back(directions_vector[i]);
                    no_redundant_directions_ipix.push_back(directions_ipix[i]);
                }
        }// for i
    }
    else if (symmetry  == pg_I3H)
    {//OK
        Matrix2D<RFLOAT>  A(3, 3);
	    Euler_angles2matrix(0,31.7174745559,0, A);
        Matrix1D<RFLOAT>  _5_fold_axis_1_by_5_fold_axis_2(3);
        _5_fold_axis_1_by_5_fold_axis_2 = A * vectorR3(0., 0., 1.);
        _5_fold_axis_1_by_5_fold_axis_2.selfNormalize();
        Matrix1D<RFLOAT>  _5_fold_axis_2_by_3_fold_axis(3);
        _5_fold_axis_2_by_3_fold_axis = A * vectorR3(0.187592467856686,
                                        -0.303530987314591,
                                        -0.491123477863004);
        _5_fold_axis_2_by_3_fold_axis.selfNormalize();
        Matrix1D<RFLOAT>  _3_fold_axis_by_5_fold_axis_1(3);
        _3_fold_axis_by_5_fold_axis_1 = A * vectorR3(0.187592467856686,
                                        0.303530987314591,
                                        -0.491123477863004);
        _3_fold_axis_by_5_fold_axis_1.selfNormalize();
        Matrix1D<RFLOAT>  _3_fold_axis_by_2_fold_axis(3);
        _3_fold_axis_by_2_fold_axis = vectorR3(0.,1.,0.);
        _3_fold_axis_by_2_fold_axis.selfNormalize();
        for (long int i = 0; i < rot_angles.size(); i++)
        {
            if (
                dotProduct(directions_vector[i],
		           _5_fold_axis_2_by_3_fold_axis)   >= 0 &&
                dotProduct(directions_vector[i],
		           _3_fold_axis_by_5_fold_axis_1)   >= 0 &&
		        dotProduct(directions_vector[i],
		           _5_fold_axis_1_by_5_fold_axis_2) >= 0 &&
                dotProduct(directions_vector[i],
                   _3_fold_axis_by_2_fold_axis)     >= 0
            )
            {
                no_redundant_rot_angles.push_back(rot_angles[i]);
                no_redundant_tilt_angles.push_back(tilt_angles[i]);
                no_redundant_directions_vector.push_back(directions_vector[i]);
                no_redundant_directions_ipix.push_back(directions_ipix[i]);
            }
        }// for i
    }
    else if (symmetry  == pg_I4H)
    {//OK
        Matrix2D<RFLOAT>  A(3, 3);
	Euler_angles2matrix(0,-31.7174745559,0, A);
        Matrix1D<RFLOAT>  _5_fold_axis_1_by_5_fold_axis_2(3);
        _5_fold_axis_1_by_5_fold_axis_2 = A * vectorR3(0., 0., 1.);
        _5_fold_axis_1_by_5_fold_axis_2.selfNormalize();
        Matrix1D<RFLOAT>  _5_fold_axis_2_by_3_fold_axis(3);
        _5_fold_axis_2_by_3_fold_axis = A * vectorR3(0.187592467856686,
                                        -0.303530987314591,
                                        -0.491123477863004);
        _5_fold_axis_2_by_3_fold_axis.selfNormalize();
        Matrix1D<RFLOAT>  _3_fold_axis_by_5_fold_axis_1(3);
        _3_fold_axis_by_5_fold_axis_1 = A * vectorR3(0.187592467856686,
                                        0.303530987314591,
                                        -0.491123477863004);
        _3_fold_axis_by_5_fold_axis_1.selfNormalize();
        Matrix1D<RFLOAT>  _3_fold_axis_by_2_fold_axis(3);
        _3_fold_axis_by_2_fold_axis = vectorR3(0.,1.,0.);
        _3_fold_axis_by_2_fold_axis.selfNormalize();
        for (long int i = 0; i < rot_angles.size(); i++)
        {
            if (
                dotProduct(directions_vector[i],
		           _5_fold_axis_2_by_3_fold_axis)   <= 0 &&
                dotProduct(directions_vector[i],
		           _3_fold_axis_by_5_fold_axis_1)   <= 0 &&
		        dotProduct(directions_vector[i],
		           _5_fold_axis_1_by_5_fold_axis_2) <= 0 &&
                dotProduct(directions_vector[i],
                   _3_fold_axis_by_2_fold_axis)     >= 0
            )
            {
                no_redundant_rot_angles.push_back(rot_angles[i]);
                no_redundant_tilt_angles.push_back(tilt_angles[i]);
                no_redundant_directions_vector.push_back(directions_vector[i]);
                no_redundant_directions_ipix.push_back(directions_ipix[i]);
            }
        }// for i
    }
    else if (symmetry  == pg_I5H)
    {//OK
        std::cerr << "ERROR: pg_I5H Symmetry not implemented" << std::endl;
        exit(0);
    }
    else
    {
        std::cerr << "ERROR: Symmetry " << symmetry  << "is not known" << std::endl;
        exit(0);
    }


    // Now overwrite the rot/tilt_angles and directions_vectors with their no_redundant counterparts
    rot_angles = no_redundant_rot_angles;
    tilt_angles = no_redundant_tilt_angles;
    directions_vector = no_redundant_directions_vector;
    directions_ipix = no_redundant_directions_ipix;


}


#undef DEBUG_SAMPLING
