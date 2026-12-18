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

#include <unistd.h>
#include <limits.h>
#include <string.h>
#include "src/gui_mainwindow.h"
#include <src/args.h>

#ifdef HAVE_CONFIG_H
#include "config.h"
#endif


int main(int argc, char *argv[])
{
	// Handle headless CLI flags BEFORE any FLTK display/X11 initialization
	if (checkParameter(argc, argv, "--help"))
	{
		std::cerr << "RELION-5 Neon GUI (" << g_RELION_VERSION << ")" << std::endl;
		std::cerr << " [--refresh 2]  : refresh rate in seconds" << std::endl;
		std::cerr << " [--idle 3600]  : quit GUI after this many second" << std::endl;
		std::cerr << " [--readonly]   : limited version of GUI that does not touch any files" << std::endl;
		std::cerr << " [--tomo]       : show tomography-specific GUI" << std::endl;
		std::cerr << " [--ccpem]      : use the ccpem pipeliner" << std::endl;
		std::cerr << " [--do_projdir] : Don't confirm the creation of a new project directory, just make it if it doesn't exist" << std::endl;
		std::cerr << " [--version]    : show the version of this program" << std::endl;
		exit(0);
	}
	else if (checkParameter(argc, argv, "--version"))
	{
		// Keep --version output 100% stock-compatible
		PRINT_VERSION_INFO();
		exit(0);
	}

	relion_neon::applyRelionNeonDisplayInit(argv[0]);

	char my_dir[PATH_MAX];
	char* res = getcwd(my_dir, sizeof(my_dir));
	std::string s = (res != NULL) ? std::string(res) : std::string(".");
	size_t pos = s.find_last_of('/');
	std::string basename = (pos == std::string::npos) ? s : s.substr(pos + 1);
	if (basename.size() > 35)
		basename = basename.substr(basename.size() - 35);

	std::string title_str = std::string("RELION-5 Neon (") + g_RELION_VERSION + ")";
#ifdef PACKAGE_VERSION
	title_str += PACKAGE_VERSION;
#endif
	title_str += ": " + basename;

	try
	{
		FileName fn_pipe = getParameter(argc, argv, "--pipeline", "default");
		int _update_every_sec = textToInteger(getParameter(argc, argv, "--refresh", "2"));
		int _exit_after_sec = textToInteger(getParameter(argc, argv, "--idle", "3600"));
		bool _do_read_only = checkParameter(argc, argv, "--readonly");
		bool _do_tomo = checkParameter(argc, argv, "--tomo");
		bool _use_ccpem_pipeliner = checkParameter(argc, argv, "--ccpem");
		bool _do_projdir = checkParameter(argc, argv, "--do_projdir");

		int init_w = relion_neon::scaled(960);
		int init_h = relion_neon::scaled(GUIHEIGHT_EXT);
		relion_neon::clampWindowToWorkArea(init_w, init_h);

		GuiMainWindow window(init_w, init_h, title_str.c_str(), fn_pipe, _update_every_sec, _exit_after_sec, _do_read_only, _do_tomo, _use_ccpem_pipeliner, _do_projdir);

		// Show and run the window
		window.show();
		Fl::run();
	}
	catch (RelionError XE)
	{
		std::cerr << XE;
		return RELION_EXIT_FAILURE;
	}

	return RELION_EXIT_SUCCESS;
}
