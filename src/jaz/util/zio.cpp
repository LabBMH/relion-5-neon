#include "zio.h"
#include <src/pipeline_control.h>
#include <string.h>
#include <stdio.h>


std::vector<double> ZIO::readDoubles(std::string fn)
{
	std::vector<double> out(0);
	std::ifstream ifs(fn);	
	std::string line;
	
	if (!ifs)
	{
		REPORT_ERROR("ZIO::readDoubles: unable to read "+fn);
	}
	
	out.reserve(128);
	
	while (std::getline(ifs, line))
	{
		std::stringstream sts;
		sts << line;
		
		double d;
		sts >> d;
		
		out.push_back(d);
	}
	
	return out;
}

std::vector<int> ZIO::readInts(std::string fn)
{
	std::vector<int> out(0);
	std::ifstream ifs(fn);
	
	if (!ifs)
	{
		REPORT_ERROR("ZIO::readInts: unable to read "+fn);
	}
	
	std::string line;

	out.reserve(128);

	while (std::getline(ifs, line))
	{
		std::stringstream sts;
		sts << line;

		int i;
		sts >> i;

		out.push_back(i);
	}

	return out;
}

std::vector<std::vector<double>> ZIO::readFixedDoublesTable(std::string fn, int cols, char delim)
{
	std::vector<std::vector<double>> out(0);
	
	std::ifstream ifs(fn);

	if (!ifs)
	{
		REPORT_ERROR_STR("ZIO::readFixedDoublesTable: unable to read "+fn);
	}
	
	std::string line;
	
	out.reserve(128);
	
	int i = -1;
	
	while (std::getline(ifs, line))
	{
		out.push_back(std::vector<double>(cols, 0.0));
		i++;

		if (delim != ' ')
		{
			for (int i = 0; i < line.length(); i++)
			{
				if (line[i] == delim)
				{
					line[i] = ' ';
				}
			}
		}
		
		std::stringstream sts;
		sts << line;
		
		for (int c = 0; c < cols; c++)
		{
			double d;
			sts >> d;
			
			out[i][c] = d;
		}
	}
	
	return out;
}

std::vector<std::vector<double> > ZIO::readDoublesTable(std::string fn, char delim)
{
	std::vector<std::vector<double>> out(0);
	
	std::ifstream ifs(fn);

	if (!ifs)
	{
		REPORT_ERROR_STR("ZIO::readFixedDoublesTable: unable to read "+fn);
	}
	
	std::string line;
	
	out.reserve(128);
	
	int i = -1;
	
	while (std::getline(ifs, line))
	{
		out.push_back(std::vector<double>());
		i++;

		if (delim != ' ')
		{
			for (int i = 0; i < line.length(); i++)
			{
				if (line[i] == delim)
				{
					line[i] = ' ';
				}
			}
		}
		
		out[i].reserve(line.length()/5 + 1);
		
		std::stringstream sts;
		sts << line;
				
		double d;
		
		while (sts >> d)
		{
			out[i].push_back(d);
		}
	}
	
	return out;
}

std::vector<std::string> ZIO::split(const std::string &s, const std::string &delimiter)
{
	std::vector<std::string> out;
	
	char* cstr = const_cast<char*>(s.c_str());
	char* current = strtok(cstr, delimiter.c_str());
	
	while (current != NULL)
	{
		out.push_back(current);
		current = strtok(0, delimiter.c_str());
	}
	
	return out;
}

std::string ZIO::itoa(double num)
{
	std::ostringstream sts;
	sts << num;
	
	return sts.str();
}

bool ZIO::beginsWith(const std::string &string, const std::string &prefix)
{
	return string.length() >= prefix.length() 
			&& string.substr(0, prefix.length()) == prefix;
}

bool ZIO::endsWith(const std::string &string, const std::string &prefix)
{
	return string.length() >= prefix.length() 
			&& string.substr(string.length() - prefix.length()) == prefix;
}

#include <cerrno>
#include <sys/stat.h>

namespace {
bool posixMkdirRecursive(const std::string &raw_path)
{
	if (raw_path.empty()) return true;
	std::string path = raw_path;
	while (path.size() > 1 && path.back() == '/') path.pop_back();
	struct stat st;
	if (stat(path.c_str(), &st) == 0)
		return S_ISDIR(st.st_mode);

	std::string cur;
	cur.reserve(path.size());
	size_t i = 0;
	if (path[0] == '/')
	{
		cur.push_back('/');
		i = 1;
	}
	while (i < path.size())
	{
		size_t slash = path.find('/', i);
		if (slash == std::string::npos) slash = path.size();
		if (slash > i)
		{
			if (!cur.empty() && cur.back() != '/') cur.push_back('/');
			cur.append(path, i, slash - i);
			if (::mkdir(cur.c_str(), 0777) != 0 && errno != EEXIST)
			{
				if (stat(cur.c_str(), &st) != 0 || !S_ISDIR(st.st_mode))
					return false;
			}
		}
		i = slash + 1;
	}
	return (stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode));
}
} // anonymous namespace

void ZIO::makeDir(const std::string& dir)
{
	if (!posixMkdirRecursive(dir))
	{
		REPORT_ERROR("ZIO::makeDir: unable to create directory: " + dir);
	}
}

std::string ZIO::makeOutputDir(const std::string& dir)
{
	std::string out = dir;

	const int len = out.length();

	if (len > 0)
	{
		if (out[len-1] != '/')
		{
			out = out + "/";
		}

		if (!posixMkdirRecursive(out))
		{
			REPORT_ERROR("ZIO::makeOutputDir: unable to create directory: " + out);
		}
	}

	return out;
}

std::string ZIO::ensureEndingSlash(const std::string &dir)
{
	std::string out = dir;
	
	const int len = out.length();
	
	if (len > 0)
	{
		if (out[len-1] != '/')
		{
			out = out + "/";
		}
	}
	
	return out;
}

void ZIO::ensureParentDir(const std::string &path)
{
	if (path.find_last_of("/") != std::string::npos)
	{
		std::string dir = path.substr(0, path.find_last_of("/"));

		if (!posixMkdirRecursive(dir))
		{
			REPORT_ERROR("ZIO::ensureParentDir: unable to create directory: " + dir);
		}
	}
}

std::string ZIO::prepareTomoOutputDirectory(const std::string &dir, int argc, char *argv[])
{
	std::string outDir = dir;

	if (outDir[outDir.length()-1] != '/')
	{
		outDir = outDir + "/";
	}

	if (!posixMkdirRecursive(outDir))
	{
		REPORT_ERROR("ZIO::prepareSpaOutputDirectory: unable to create directory "+outDir);
	}

	if (!is_under_pipeline_control())
	{
		std::ofstream ofs(outDir+"note.txt");

		ofs << "Command:\n\n";

		for (int i = 0; i < argc; i++)
		{
			ofs << argv[i] << ' ';
		}

		ofs << '\n';
	}

	return outDir;
}

std::string ZIO::prepareSpaOutputDirectory(const std::string &dir)
{
	std::string outDir = dir;

	if (outDir[outDir.length()-1] != '/')
	{
		outDir = outDir + "/";
	}

	if (!posixMkdirRecursive(outDir))
	{
		REPORT_ERROR("ZIO::prepareSpaOutputDirectory: unable to create directory "+outDir);
	}

	return outDir;
}

bool ZIO::fileExists(std::string filename)
{
	struct stat buffer;
	return (stat(filename.c_str(), &buffer) == 0);
}
