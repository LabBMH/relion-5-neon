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
#include "src/image.h"

//#define DEBUG_REGULARISE_HELICAL_SEGMENTS

// Get size of datatype
unsigned long  gettypesize(DataType type)
{
	unsigned long	size;

	switch ( type ) {
		case UChar: case SChar:  size = sizeof(char); break;
		case UShort: case SShort: size = sizeof(short); break;
		case UInt: case Int:     size = sizeof(int); break;
		case Float:              size = sizeof(float); break;
		case Double:             size = sizeof(RFLOAT); break;
		case Boolean:            size = sizeof(bool); break;
		case Float16:            size = sizeof(short); break;
		case UHalf: REPORT_ERROR("Logic error: UHalf (4-bit) needs special consideration. Don't use this function."); break;
		default: size = 0;
	}

	return(size);
}

int datatypeString2Int(std::string s)
{
	toLower(s);
	if (!strcmp(s.c_str(),"uchar"))
	{
		return UChar;
	}
	else if (!strcmp(s.c_str(),"ushort"))
	{
		return UShort;
	}
	else if (!strcmp(s.c_str(),"short"))
	{
		return SShort;
	}
	else if (!strcmp(s.c_str(),"uint"))
	{
		return UInt;
	}
	else if (!strcmp(s.c_str(),"int"))
	{
		return Int;
	}
	else if (!strcmp(s.c_str(),"float"))
	{
		return Float;
	}
	else if (!strcmp(s.c_str(),"float16"))
	{
		return Float16;
	}
	else REPORT_ERROR("datatypeString2int; unknown datatype");
}

// Some image-specific operations
void normalise(
               Image<RFLOAT> &I,
               int bg_radius,
               RFLOAT white_dust_stddev,
               RFLOAT black_dust_stddev,
               bool do_ramp,
               bool is_helical_segment,
               RFLOAT helical_mask_tube_outer_radius_pix,
               RFLOAT tilt_deg,
               RFLOAT psi_deg)
{
	RFLOAT avg, stddev;

	if (2*bg_radius > XSIZE(I()))
		REPORT_ERROR("normalise ERROR: 2*bg_radius is larger than image size!");

	if ( (is_helical_segment) && ( (2 * (helical_mask_tube_outer_radius_pix + 1)) > XSIZE(I()) ) )
		REPORT_ERROR("normalise ERROR: Diameter of helical tube is larger than image size!");

	if (is_helical_segment)
	{
		if (I().getDim() == 2)
			tilt_deg = 0.;
	}

	if (white_dust_stddev > 0. || black_dust_stddev > 0.)
	{
		// Calculate initial avg and stddev values
		calculateBackgroundAvgStddev(I, avg, stddev, bg_radius,
		                             is_helical_segment, helical_mask_tube_outer_radius_pix, tilt_deg, psi_deg);

		// Remove white and black noise
		if (white_dust_stddev > 0.)
			removeDust(I, true, white_dust_stddev, avg, stddev);
		if (black_dust_stddev > 0.)
			removeDust(I, false, black_dust_stddev, avg, stddev);
	}

	if (do_ramp)
		subtractBackgroundRamp(I, bg_radius,
		                       is_helical_segment, helical_mask_tube_outer_radius_pix, tilt_deg, psi_deg);

	// Calculate avg and stddev (also redo if dust was removed!)
	calculateBackgroundAvgStddev(I, avg, stddev, bg_radius,
	                             is_helical_segment, helical_mask_tube_outer_radius_pix, tilt_deg, psi_deg);

	if (stddev < 1e-10)
	{
		std::cerr << " WARNING! Stddev of image " << I.name() << " is zero! Skipping normalisation..." << std::endl;
	}
	else
	{
		// Subtract avg and divide by stddev for all pixels
		FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(I())
			DIRECT_MULTIDIM_ELEM(I(), n) = (DIRECT_MULTIDIM_ELEM(I(), n) - avg) / stddev;
	}
}

void calculateBackgroundAvgStddev(Image<RFLOAT> &I,
                                  RFLOAT &avg,
                                  RFLOAT &stddev,
                                  int bg_radius,
                                  bool is_helical_segment,
                                  RFLOAT helical_mask_tube_outer_radius_pix,
                                  RFLOAT tilt_deg,
                                  RFLOAT psi_deg)
{
	const long int bg_radius2 = (long int)bg_radius * (long int)bg_radius;
	RFLOAT sum, sum2, n, val, d;
	sum = sum2 = n = 0.;
	avg = stddev = 0.;

	if (is_helical_segment)
	{
		int dim = I().getDim();
		if ( (dim != 2) && (dim != 3) )
			REPORT_ERROR("image.cpp::calculateBackgroundAvgStddev(): 2D or 3D image is required!");
		if (dim == 2)
			tilt_deg = 0.;

		Matrix2D<RFLOAT> A(3, 3);

		// Rotate the particle (helical axes are X and Z for 2D and 3D segments respectively)
		Euler_angles2matrix(0., tilt_deg, psi_deg, A, false);
		// Don't put negative signs before tilt and psi values, use 'transpose' instead
		A = A.transpose();

		const RFLOAT a00 = A(0, 0), a01 = A(0, 1), a02 = A(0, 2);
		const RFLOAT a10 = A(1, 0), a11 = A(1, 1), a12 = A(1, 2);

#ifdef DEBUG_REGULARISE_HELICAL_SEGMENTS
		FileName fn_test;
		Image<RFLOAT> img_test;
		int angle = ROUND(fabs(psi_deg));
		fn_test = integerToString(angle);
		if (psi_deg < 0.)
			fn_test = fn_test.addExtension("neg");
		fn_test = fn_test.addExtension("mrc");
		img_test.clear();
		img_test().resize(I());
		img_test().initZeros();
		std::cout << "FileName = " << fn_test.c_str() << std::endl;
#endif

		// Calculate avg in the background pixels using scalar rotation (zero per-pixel heap allocs)
		if (dim == 2)
		{
			const long int y0 = STARTINGY(I()), yF = FINISHINGY(I());
			const long int x0 = STARTINGX(I()), xF = FINISHINGX(I());
			const long int xdim = XSIZE(I());
			const RFLOAT *data_ptr = MULTIDIM_ARRAY(I());
			for (long int i = y0, iy = 0; i <= yF; i++, iy++)
			{
				const RFLOAT a11_i = a11 * (RFLOAT)i;
				const RFLOAT *row = data_ptr + iy * xdim;
				for (long int j = x0, ix = 0; j <= xF; j++, ix++)
				{
					const RFLOAT yrot = a10 * (RFLOAT)j + a11_i;
					if (ABS(yrot) > helical_mask_tube_outer_radius_pix)
					{
						val = row[ix];
						sum += val;
						sum2 += val * val;
						n += 1.;
#ifdef DEBUG_REGULARISE_HELICAL_SEGMENTS
						A2D_ELEM(img_test(), i, j) = 1.;
#endif
					}
				}
			}
		}
		else
		{
			const long int z0 = STARTINGZ(I()), zF = FINISHINGZ(I());
			const long int y0 = STARTINGY(I()), yF = FINISHINGY(I());
			const long int x0 = STARTINGX(I()), xF = FINISHINGX(I());
			const long int xdim = XSIZE(I());
			const long int yxdim = YXSIZE(I());
			const RFLOAT *data_ptr = MULTIDIM_ARRAY(I());
			for (long int k = z0, iz = 0; k <= zF; k++, iz++)
			{
				const RFLOAT a02_k = a02 * (RFLOAT)k;
				const RFLOAT a12_k = a12 * (RFLOAT)k;
				const RFLOAT *slice = data_ptr + iz * yxdim;
				for (long int i = y0, iy = 0; i <= yF; i++, iy++)
				{
					const RFLOAT a01_i_k = a01 * (RFLOAT)i + a02_k;
					const RFLOAT a11_i_k = a11 * (RFLOAT)i + a12_k;
					const RFLOAT *row = slice + iy * xdim;
					for (long int j = x0, ix = 0; j <= xF; j++, ix++)
					{
						const RFLOAT xrot = a00 * (RFLOAT)j + a01_i_k;
						const RFLOAT yrot = a10 * (RFLOAT)j + a11_i_k;
						d = sqrt(yrot * yrot + xrot * xrot);
						if (d > helical_mask_tube_outer_radius_pix)
						{
							val = row[ix];
							sum += val;
							sum2 += val * val;
							n += 1.;
#ifdef DEBUG_REGULARISE_HELICAL_SEGMENTS
							A3D_ELEM(img_test(), k, i, j) = 1.;
#endif
						}
					}
				}
			}
		}
		if (n < 0.9)
		{
			REPORT_ERROR("image.cpp::calculateBackgroundAvgStddev(): No pixels in background are found. Radius of helical mask is too large.");
		}

		avg = sum / n;
		const RFLOAT var = (sum2 / n) - (avg * avg);
		stddev = (var > 0.) ? sqrt(var) : 0.;

#ifdef DEBUG_REGULARISE_HELICAL_SEGMENTS
		img_test.write(fn_test);
#endif
	}
	else
	{
		// Calculate avg in the background pixels
		const long int z0 = STARTINGZ(I()), zF = FINISHINGZ(I());
		const long int y0 = STARTINGY(I()), yF = FINISHINGY(I());
		const long int x0 = STARTINGX(I()), xF = FINISHINGX(I());
		const long int xdim = XSIZE(I());
		const long int yxdim = YXSIZE(I());
		const RFLOAT *data_ptr = MULTIDIM_ARRAY(I());
		for (long int k = z0, iz = 0; k <= zF; k++, iz++)
		{
			const long int k2 = k * k;
			const RFLOAT *slice = data_ptr + iz * yxdim;
			for (long int i = y0, iy = 0; i <= yF; i++, iy++)
			{
				const long int ki2 = k2 + i * i;
				const RFLOAT *row = slice + iy * xdim;
				for (long int j = x0, ix = 0; j <= xF; j++, ix++)
				{
					if (ki2 + j * j > bg_radius2)
					{
						val = row[ix];
						sum += val;
						sum2 += val * val;
						n += 1.;
					}
				}
			}
		}
		if (n < 0.9)
		{
			REPORT_ERROR("image.cpp::calculateBackgroundAvgStddev(): No pixels in background are found. Radius of circular mask is too large.");
		}

		avg = sum / n;
		const RFLOAT var = (sum2 / n) - (avg * avg);
		stddev = (var > 0.) ? sqrt(var) : 0.;
	}

	return;
}


void subtractBackgroundRamp(
                            Image<RFLOAT> &I,
                            int bg_radius,
                            bool is_helical_segment,
                            RFLOAT helical_mask_tube_outer_radius_pix,
                            RFLOAT tilt_deg,
                            RFLOAT psi_deg)
{
	if (I().getDim() == 3)
		REPORT_ERROR("ERROR %% calculateBackgroundRamp is not implemented for 3D data!");

	const long int bg_radius2 = (long int)bg_radius * (long int)bg_radius;
	const long int y0 = STARTINGY(I()), yF = FINISHINGY(I());
	const long int x0 = STARTINGX(I()), xF = FINISHINGX(I());
	const long int xdim = XSIZE(I());
	RFLOAT *data_ptr = MULTIDIM_ARRAY(I());

	// Zero-allocation scalar accumulation matching fitLeastSquaresPlane() (with w = 1.0) exactly
	RFLOAT D = 0, E = 0, F = 0, G = 0, H = 0, I_cnt = 0;
	RFLOAT J = 0, K = 0, L = 0;
	size_t npts = 0;

	if (is_helical_segment)  // not implemented for 3D data
	{
		Matrix2D<RFLOAT> A(3, 3);
		tilt_deg = 0.;

		// Rotate the particle (helical axes are X and Z for 2D and 3D segments respectively)
		// Since Z = 0, tilt_deg does not matter
		Euler_angles2matrix(0., tilt_deg, psi_deg, A, false);
		// Don't put negative signs before tilt and psi values, use 'transpose' instead
		A = A.transpose();
		const RFLOAT a10 = A(1, 0), a11 = A(1, 1);

		for (long int i = y0, iy = 0; i <= yF; i++, iy++)
		{
			const RFLOAT yd = (RFLOAT)i;
			const RFLOAT a11_i = a11 * yd;
			const RFLOAT *row = data_ptr + iy * xdim;
			for (long int j = x0, ix = 0; j <= xF; j++, ix++)
			{
				const RFLOAT xd = (RFLOAT)j;
				const RFLOAT yrot = a10 * xd + a11_i;
				if (ABS(yrot) > helical_mask_tube_outer_radius_pix)
				{
					const RFLOAT z = row[ix];
					D += xd * xd;
					E += xd * yd;
					F += xd;
					G += yd * yd;
					H += yd;
					I_cnt += 1.;
					J += xd * z;
					K += yd * z;
					L += z;
					npts++;
				}
			}
		}
		if (npts < 5)
			REPORT_ERROR("image.cpp::subtractBackgroundRamp(): Less than 5 pixels in background are found. Radius of helical mask is too large.");
	}
	else
	{
		for (long int i = y0, iy = 0; i <= yF; i++, iy++)
		{
			const long int i2 = i * i;
			const RFLOAT yd = (RFLOAT)i;
			const RFLOAT *row = data_ptr + iy * xdim;
			for (long int j = x0, ix = 0; j <= xF; j++, ix++)
			{
				if (i2 + j * j > bg_radius2)
				{
					const RFLOAT xd = (RFLOAT)j;
					const RFLOAT z = row[ix];
					D += xd * xd;
					E += xd * yd;
					F += xd;
					G += yd * yd;
					H += yd;
					I_cnt += 1.;
					J += xd * z;
					K += yd * z;
					L += z;
				}
			}
		}
	}

	const RFLOAT denom = F * F * G - 2 * E * F * H + D * H * H + E * E * I_cnt - D * G * I_cnt;
	const RFLOAT pA = (H * H * J - G * I_cnt * J + E * I_cnt * K + F * G * L - H * (F * K + E * L)) / denom;
	const RFLOAT pB = (E * I_cnt * J + F * F * K - D * I_cnt * K + D * H * L - F * (H * J + E * L)) / denom;
	const RFLOAT pC = (F * G * J - E * H * J - E * F * K + D * H * K + E * E * L - D * G * L) / denom;

	// Subtract the plane from the image
	for (long int i = y0, iy = 0; i <= yF; i++, iy++)
	{
		const RFLOAT pB_i = pB * (RFLOAT)i;
		RFLOAT *row = data_ptr + iy * xdim;
		for (long int j = x0, ix = 0; j <= xF; j++, ix++)
		{
			row[ix] -= pA * (RFLOAT)j + pB_i + pC;
		}
	}
}


void removeDust(Image<RFLOAT> &I, bool is_white, RFLOAT thresh, RFLOAT avg, RFLOAT stddev)
{
	FOR_ALL_ELEMENTS_IN_ARRAY3D(I())
	{
		RFLOAT aux =  A3D_ELEM(I(), k, i, j);
		if (is_white && aux - avg > thresh * stddev)
			A3D_ELEM(I(), k, i, j) = rnd_gaus(avg, stddev);
		else if (!is_white && aux - avg < -thresh * stddev)
			A3D_ELEM(I(), k, i, j) = rnd_gaus(avg, stddev);
	}
}

void invert_contrast(Image<RFLOAT> &I)
{
	FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(I())
	{
		DIRECT_MULTIDIM_ELEM(I(), n) *= -1;
	}
}

void rescale(Image<RFLOAT> &I, int mysize)
{
	int olddim = XSIZE(I());

	resizeMap(I(), mysize);

	// Also modify the scale in the MDmainheader (if present)
	RFLOAT oldscale, newscale;
	if (I.MDMainHeader.getValue(EMDL_IMAGE_SAMPLINGRATE_X, oldscale))
	{
		newscale = oldscale * (RFLOAT)olddim / (RFLOAT)mysize;
		I.MDMainHeader.setValue(EMDL_IMAGE_SAMPLINGRATE_X, newscale);
	}
	if (I.MDMainHeader.getValue(EMDL_IMAGE_SAMPLINGRATE_Y, oldscale))
	{
		newscale = oldscale * (RFLOAT)olddim / (RFLOAT)mysize;
		I.MDMainHeader.setValue(EMDL_IMAGE_SAMPLINGRATE_Y, newscale);
	}
	if (I().getDim() == 3 && I.MDMainHeader.getValue(EMDL_IMAGE_SAMPLINGRATE_Z, oldscale) )
	{
		newscale = oldscale * (RFLOAT)olddim / (RFLOAT)mysize;
		I.MDMainHeader.setValue(EMDL_IMAGE_SAMPLINGRATE_Z, newscale);
	}
}

void rewindow(Image<RFLOAT> &I, int mysize)
{
	// Check 2D or 3D dimensionality
	if (I().getDim() == 2)
	{
		I().window(FIRST_XMIPP_INDEX(mysize), FIRST_XMIPP_INDEX(mysize),
				   LAST_XMIPP_INDEX(mysize),  LAST_XMIPP_INDEX(mysize));
	}
	else if (I().getDim() == 3)
	{
		I().window(FIRST_XMIPP_INDEX(mysize), FIRST_XMIPP_INDEX(mysize), FIRST_XMIPP_INDEX(mysize),
				   LAST_XMIPP_INDEX(mysize),  LAST_XMIPP_INDEX(mysize),  LAST_XMIPP_INDEX(mysize));
	}
}

void getImageContrast(MultidimArray<RFLOAT> &image, RFLOAT &minval, RFLOAT &maxval, RFLOAT &sigma_contrast, bool skip_redo_minmax)
{
	// First check whether to apply sigma-contrast, i.e. set minval and maxval to the mean +/- sigma_contrast times the stddev
	bool redo_minmax = (sigma_contrast > 0. || minval != maxval);

	if (sigma_contrast > 0. || minval == maxval)
	{
		RFLOAT avg, stddev;
		image.computeStats(avg, stddev, minval, maxval);
		if (sigma_contrast > 0.)
		{
			minval = avg - sigma_contrast * stddev;
			maxval = avg + sigma_contrast * stddev;
			redo_minmax = true;
		}
	}

	if (redo_minmax && !skip_redo_minmax)
	{
		FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(image)
		{
			RFLOAT val = DIRECT_MULTIDIM_ELEM(image, n);
			if (val > maxval)
				DIRECT_MULTIDIM_ELEM(image, n) = maxval;
			else if (val < minval)
				DIRECT_MULTIDIM_ELEM(image, n) = minval;
		}
	}
}
