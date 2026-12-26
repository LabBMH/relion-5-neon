#include <set>
#include <src/metadata_table.h>
#include <src/jaz/single_particle/io/star_converter.h>
#include <src/jaz/single_particle/obs_model.h>

int main(int argc, char *argv[])
{
	if (argc < 4)
	{
		std::cerr << "usage: relion_merge_particles <input1> <input2> ... <inputN> <output>\n";
		return RELION_EXIT_FAILURE;
	}

	try
	{
		const int srcCount = argc - 2;
		std::string destFn = argv[argc-1];

		std::vector<MetaDataTable> particleMdts(srcCount);
		std::vector<ObservationModel> obsModels(srcCount);

		std::cout << "merging: " << std::endl;

		for (int i = 0; i < srcCount; i++)
		{
			std::string srcFn = argv[i+1];

			std::cout << "    " << srcFn << std::endl;
			ObservationModel::loadSafely(srcFn, obsModels[i], particleMdts[i]);
		}

		std::cout << "into: " << destFn << std::endl;

		std::vector<std::vector<int>> optGrTransl(srcCount);
		std::set<std::string> seen_og_names;

		MetaDataTable particleOut, opticsOut;

		for (int i = 0; i < srcCount; i++)
		{
			const int ogc = obsModels[i].opticsMdt.numberOfObjects();
			optGrTransl[i].resize(ogc);

			for (int g = 0; g < ogc; g++)
			{
				opticsOut.addObject(obsModels[i].opticsMdt.getObject(g));

				const int ogNew = opticsOut.numberOfObjects() - 1;

				opticsOut.setValue(EMDL_IMAGE_OPTICS_GROUP, ogNew+1, ogNew);

				if (opticsOut.containsLabel(EMDL_IMAGE_OPTICS_GROUP_NAME))
				{
					std::string ogName;
					opticsOut.getValue(EMDL_IMAGE_OPTICS_GROUP_NAME, ogName, ogNew);
					if (ogName.empty() || seen_og_names.count(ogName))
					{
						std::string base = ogName.empty() ? "opticsGroup" : ogName;
						std::string candidate = base + "_" + integerToString(ogNew + 1);
						int suffix = ogNew + 2;
						while (seen_og_names.count(candidate))
							candidate = base + "_" + integerToString(suffix++);
						ogName = candidate;
						opticsOut.setValue(EMDL_IMAGE_OPTICS_GROUP_NAME, ogName, ogNew);
					}
					seen_og_names.insert(ogName);
				}

				optGrTransl[i][g] = ogNew;
			}

			const int pc = particleMdts[i].numberOfObjects();

			for (int p = 0; p < pc; p++)
			{
				particleOut.addObject(particleMdts[i].getObject(p));

				const int pNew = particleOut.numberOfObjects() - 1;

				int og0 = 0;
				if (!particleOut.getValue(EMDL_IMAGE_OPTICS_GROUP, og0, pNew))
					REPORT_ERROR("ERROR: missing rlnOpticsGroup in input file " + std::string(argv[i+1]));
				og0--;
				if (og0 < 0 || og0 >= ogc)
					REPORT_ERROR("ERROR: rlnOpticsGroup " + integerToString(og0 + 1) +
					             " out of range (1.." + integerToString(ogc) + ") in " + std::string(argv[i+1]));

				int og1 = optGrTransl[i][og0];
				particleOut.setValue(EMDL_IMAGE_OPTICS_GROUP, og1+1, pNew);
			}
		}

		ObservationModel::saveNew(particleOut, opticsOut, obsModels[0].generalMdt, destFn);
	}
	catch (RelionError XE)
	{
		std::cerr << XE;
		return RELION_EXIT_FAILURE;
	}

	return RELION_EXIT_SUCCESS;
}
