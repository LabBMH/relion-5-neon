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
/***************************************************************************
 *
 * Authors:		 J.R. Bilbao-Castro (jrbcast@ace.ual.es)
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
 *	All comments concerning this program package may be sent to the
 *	e-mail address 'xmipp@cnb.csic.es'
 ***************************************************************************/

#include <algorithm>
#include <atomic>
#include <charconv>
#include <clocale>
#include <locale.h>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <locale>
#include <memory>
#include <random>
#include <sys/stat.h>
#include <unordered_map>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "src/metadata_table.h"
#include "src/neon_env.h"
#include "src/metadata_label.h"

namespace
{

struct ScopedCNumericLocale
{
	locale_t prev;
	ScopedCNumericLocale()
	{
		static locale_t c_loc = newlocale(LC_NUMERIC_MASK, "C", (locale_t)0);
		prev = (c_loc != (locale_t)0) ? uselocale(c_loc) : (locale_t)0;
	}
	~ScopedCNumericLocale()
	{
		if (prev != (locale_t)0)
			uselocale(prev);
	}
};

inline double parseDoubleToken(const char *p, size_t len)
{
	if (len == 0)
		return 0.0;

	const unsigned char c0 = static_cast<unsigned char>(p[0]);
	const bool fast_cand = (c0 >= '0' && c0 <= '9') ||
	                       (c0 == '-' && len > 1 &&
	                        static_cast<unsigned char>(p[1]) >= '0' &&
	                        static_cast<unsigned char>(p[1]) <= '9');
	if (fast_cand)
	{
#if defined(__cpp_lib_to_chars) && __cpp_lib_to_chars >= 201611L
		double v = 0.0;
		std::from_chars_result res = std::from_chars(p, p + len, v);
		if (res.ec == std::errc() && res.ptr == p + len && std::isfinite(v))
			return v;
#else
		if (len < 63)
		{
			static locale_t c_loc = newlocale(LC_NUMERIC_MASK, "C", (locale_t)0);
			char tmp[64];
			std::memcpy(tmp, p, len);
			tmp[len] = '\0';
			char *endp = nullptr;
			errno = 0;
			double v = strtod_l(tmp, &endp, c_loc);
			if (errno == 0 && endp == tmp + len && std::isfinite(v))
				return v;
		}
#endif
	}

	// Exact stock fallback for leading '+', leading '.', nan/inf (stock sets 0.0), overflow, etc.
	std::istringstream iss(std::string(p, len));
	iss.imbue(std::locale::classic());
	double v = 0.0;
	iss >> v;
	return v;
}

inline long parseLongToken(const char *p, size_t len)
{
	if (len == 0)
		return 0;

	long v = 0;
	std::from_chars_result res = std::from_chars(p, p + len, v);
	if (res.ec == std::errc() && res.ptr == p + len)
		return v;

	std::istringstream iss(std::string(p, len));
	iss.imbue(std::locale::classic());
	v = 0;
	iss >> v;
	return v;
}

inline bool parseBoolToken(const char *p, size_t len)
{
	if (len == 1)
	{
		if (p[0] == '0') return false;
		if (p[0] == '1') return true;
	}
	std::istringstream iss(std::string(p, len));
	iss.imbue(std::locale::classic());
	bool v = false;
	iss >> v;
	return v;
}

inline void parseIntVecToken(const char *p, size_t len, std::vector<int> &out)
{
	out.clear();
	const char *cur = p;
	const char *end = p + len;
	while (cur < end)
	{
		while (cur < end && (*cur == '[' || *cur == ',' || *cur == ']'))
			cur++;
		if (cur >= end)
			break;
		const char *tok_start = cur;
		while (cur < end && *cur != '[' && *cur != ',' && *cur != ']')
			cur++;
		int v = 0;
		std::from_chars_result res = std::from_chars(tok_start, cur, v);
		if (res.ec != std::errc() || res.ptr != cur)
		{
			std::istringstream iss(std::string(tok_start, static_cast<size_t>(cur - tok_start)));
			iss.imbue(std::locale::classic());
			v = 0;
			iss >> v;
		}
		out.push_back(v);
	}
}

inline void parseDoubleVecToken(const char *p, size_t len, std::vector<double> &out)
{
	out.clear();
	const char *cur = p;
	const char *end = p + len;
	while (cur < end)
	{
		while (cur < end && (*cur == '[' || *cur == ',' || *cur == ']'))
			cur++;
		if (cur >= end)
			break;
		const char *tok_start = cur;
		while (cur < end && *cur != '[' && *cur != ',' && *cur != ']')
			cur++;
		out.push_back(parseDoubleToken(tok_start, static_cast<size_t>(cur - tok_start)));
	}
}

inline size_t chooseReadBufferSize(const std::string &path)
{
	constexpr size_t kMinBuf = 64ULL << 10;  // 64 KiB
	constexpr size_t kMaxBuf = 4ULL << 20;   // 4 MiB
	struct stat st;
	if (::stat(path.c_str(), &st) == 0 && st.st_size > 0)
	{
		const size_t sz = static_cast<size_t>(st.st_size) + 4096ULL;
		return std::max(kMinBuf, std::min(kMaxBuf, sz));
	}
	return 256ULL << 10;
}

inline uint64_t splitmix64(uint64_t x)
{
	x += 0x9e3779b97f4a7c15ULL;
	x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
	x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
	return x ^ (x >> 31);
}

struct GridCellKey
{
	int64_t x, y, z;
	bool operator==(const GridCellKey &o) const
	{
		return x == o.x && y == o.y && z == o.z;
	}
};

struct GridCellKeyHash
{
	size_t operator()(const GridCellKey &k) const
	{
		uint64_t h = splitmix64(static_cast<uint64_t>(k.x));
		h ^= splitmix64(static_cast<uint64_t>(k.y) + 0x9e3779b97f4a7c15ULL);
		h ^= splitmix64(static_cast<uint64_t>(k.z) + 0xbf58476d1ce4e5b9ULL);
		return static_cast<size_t>(h);
	}
};

struct ExactDoubleTupleKey
{
	double x, y, z;
	bool operator==(const ExactDoubleTupleKey &o) const
	{
		return x == o.x && y == o.y && z == o.z;
	}
};

struct ExactDoubleTupleHash
{
	static inline uint64_t dblBits(double d)
	{
		if (d == 0.0) d = 0.0; // normalize -0.0 -> +0.0
		uint64_t u = 0;
		std::memcpy(&u, &d, sizeof(u));
		return u;
	}
	size_t operator()(const ExactDoubleTupleKey &k) const
	{
		uint64_t h = splitmix64(dblBits(k.x));
		h ^= splitmix64(dblBits(k.y) + 0x9e3779b97f4a7c15ULL);
		h ^= splitmix64(dblBits(k.z) + 0xbf58476d1ce4e5b9ULL);
		return static_cast<size_t>(h);
	}
};

// Sparse-table Range Minimum Query (RMQ) over original MD2 indices.
// O(N log N) build, O(1) query -> guarantees exact lowest-index first-match in O(1).
class SparseTableMinLong
{
public:
	void build(const std::vector<long> &vals)
	{
		const size_t n = vals.size();
		lg_.assign(n + 1, 0);
		for (size_t i = 2; i <= n; i++)
			lg_[i] = lg_[i >> 1] + 1;
		const size_t K = (n > 0) ? (static_cast<size_t>(lg_[n]) + 1) : 0;
		st_.assign(K, std::vector<long>(n));
		if (n == 0) return;
		st_[0] = vals;
		for (size_t k = 1; k < K; k++)
		{
			const size_t span = size_t(1) << (k - 1);
			const size_t limit = n - (size_t(1) << k) + 1;
			const std::vector<long> &prev = st_[k - 1];
			std::vector<long> &cur = st_[k];
			for (size_t i = 0; i < limit; i++)
				cur[i] = std::min(prev[i], prev[i + span]);
		}
	}

	inline long query(size_t l, size_t r_inclusive) const
	{
		const size_t len = r_inclusive - l + 1;
		const int k = lg_[len];
		return std::min(st_[k][l], st_[k][r_inclusive + 1 - (size_t(1) << k)]);
	}

private:
	std::vector<int> lg_;
	std::vector<std::vector<long>> st_;
};

} // namespace

uint64_t MetaDataTable::nextSchemaId()
{
	static std::atomic<uint64_t> counter(1);
	return counter.fetch_add(1, std::memory_order_relaxed);
}

bool MetaDataTable::hasSameStorageLayout(const MetaDataTable *other) const
{
	if (other == this) return true;
	if (other == nullptr) return false;
	if (cached_src_schema_id == other->schema_id && cached_my_schema_id == schema_id)
		return cached_same_layout;

	bool same = (doubleLabels == other->doubleLabels &&
	             intLabels == other->intLabels &&
	             boolLabels == other->boolLabels &&
	             stringLabels == other->stringLabels &&
	             intVectorLabels == other->intVectorLabels &&
	             doubleVectorLabels == other->doubleVectorLabels &&
	             unknownLabels == other->unknownLabels &&
	             activeLabels == other->activeLabels &&
	             unknownLabelNames == other->unknownLabelNames &&
	             unknownLabelPosition2Offset == other->unknownLabelPosition2Offset);
	if (same)
	{
		for (size_t i = 0; i < activeLabels.size(); i++)
		{
			const EMDLabel l = activeLabels[i];
			if (l != EMDL_UNKNOWN_LABEL && label2offset[l] != other->label2offset[l])
			{
				same = false;
				break;
			}
		}
	}

	cached_src_schema_id = other->schema_id;
	cached_my_schema_id = schema_id;
	cached_same_layout = same;
	return same;
}

MetaDataTable::MetaDataTable()
:	objects(0),
	label2offset(EMDL_LAST_LABEL, -1),
	current_objectID(0),
	doubleLabels(0),
	intLabels(0),
	boolLabels(0),
	stringLabels(0),
    intVectorLabels(0),
    doubleVectorLabels(0),
	unknownLabels(0),
	isList(false),
	name(""),
	comment(""),
	version(CURRENT_MDT_VERSION),
	schema_id(nextSchemaId()),
	cached_src_schema_id(0),
	cached_my_schema_id(0),
	cached_same_layout(false),
	activeLabels(0)
{
}

MetaDataTable::MetaDataTable(const MetaDataTable &MD)
:	objects(MD.objects.size()),
	label2offset(MD.label2offset),
	unknownLabelPosition2Offset(MD.unknownLabelPosition2Offset),
	unknownLabelNames(MD.unknownLabelNames),
	current_objectID(0),
	doubleLabels(MD.doubleLabels),
	intLabels(MD.intLabels),
	boolLabels(MD.boolLabels),
	stringLabels(MD.stringLabels),
    intVectorLabels(MD.intVectorLabels),
	doubleVectorLabels(MD.doubleVectorLabels),
	unknownLabels(MD.unknownLabels),
	isList(MD.isList),
	name(MD.name),
	comment(MD.comment),
	version(MD.version),
	schema_id(nextSchemaId()),
	cached_src_schema_id(0),
	cached_my_schema_id(0),
	cached_same_layout(false),
	activeLabels(MD.activeLabels)
{
	for (size_t idx = 0; idx < MD.objects.size(); idx++)
	{
		objects[idx] = new MetaDataContainer(*(MD.objects[idx]));
		objects[idx]->table = this;
	}
}

MetaDataTable& MetaDataTable::operator = (const MetaDataTable &MD)
{
	if (this != &MD)
	{
		clear();

		objects.resize(MD.objects.size());
		label2offset = MD.label2offset;
		unknownLabelPosition2Offset = MD.unknownLabelPosition2Offset;
		unknownLabelNames = MD.unknownLabelNames;
		current_objectID = 0;
		doubleLabels = MD.doubleLabels;
		intLabels = MD.intLabels;
		boolLabels = MD.boolLabels;
		stringLabels = MD.stringLabels;
        intVectorLabels = MD.intVectorLabels;
        doubleVectorLabels = MD.doubleVectorLabels;
		unknownLabels = MD.unknownLabels;

		isList = MD.isList;
		name = MD.name;
		comment = MD.comment;
		version = MD.version;
		schema_id = nextSchemaId();
		cached_src_schema_id = 0;
		cached_my_schema_id = 0;
		cached_same_layout = false;

		activeLabels = MD.activeLabels;

		for (long int idx = 0; idx < MD.objects.size(); idx++)
		{
			objects[idx] = new MetaDataContainer(this, MD.objects[idx]);
			objects[idx]->table = this;
		}
	}

	return *this;
}

void MetaDataTable::setIsList(bool is_list)
{
	isList = is_list;
}

MetaDataTable::~MetaDataTable()
{
	for (long i = 0; i < objects.size(); i++)
	{
		delete objects[i];
	}
}

bool MetaDataTable::isEmpty() const
{
	return (objects.size()==0);
}

size_t MetaDataTable::numberOfObjects() const
{
	return objects.size();
}

void MetaDataTable::clear()
{
	for (long i = 0; i < objects.size(); i++)
	{
		delete objects[i];
	}
	objects.clear();

	label2offset = std::vector<long>(EMDL_LAST_LABEL, -1);
	current_objectID = 0;
	unknownLabelPosition2Offset.clear();
	unknownLabelNames.clear();

	doubleLabels = 0;
	intLabels = 0;
	boolLabels = 0;
	stringLabels = 0;
	intVectorLabels = 0;
	doubleVectorLabels = 0;
	unknownLabels = 0;

	isList = false;
	name = "";
	comment = "";
	version = CURRENT_MDT_VERSION;
	schema_id = nextSchemaId();
	cached_src_schema_id = 0;
	cached_my_schema_id = 0;
	cached_same_layout = false;

	activeLabels.clear();
}

void MetaDataTable::setComment(const std::string newComment)
{
	comment = newComment;
}

std::string MetaDataTable::getComment() const
{
	return comment;
}

bool MetaDataTable::containsComment() const
{
	return (comment != std::string(""));
}

void MetaDataTable::setName(const std::string newName)
{
	name = newName;
}

std::string MetaDataTable::getName() const
{
	return name;
}

void MetaDataTable::setVersion(int v)
{
	version = v;
}

int MetaDataTable::getVersion() const
{
	return version;
}

int MetaDataTable::getCurrentVersion()
{
	return CURRENT_MDT_VERSION;
}

std::string MetaDataTable::getUnknownLabelNameAt(int i) const
{
	if (activeLabels[i] != EMDL_UNKNOWN_LABEL)
		REPORT_ERROR("MetaDataTable::getUnknownLabelNameAt(): the requested column is not an unknown label.");

	return unknownLabelNames[unknownLabelPosition2Offset[i]];
}

bool MetaDataTable::getValueToString(EMDLabel label, std::string &value, long objectID, bool escape) const
{
	// SHWS 18jul2018: this function previously had a stringstream, but it greatly slowed down
	// writing of large STAR files in some strange circumstances (with large data.star
	// and model.star files in refinement)
	// Therefore replaced the strstream with faster snprintf
	//
	// JZ 9aug2018: still using a stringstream for vector<double> fields
	// => Avoid vector-valued columns in particle star-files.

	char buffer[14];

	if (EMDL::isString(label))
	{
		if (!getValue(label, value, objectID))
			return false;

		if (escape)
			escapeStringForSTAR(value);

		return true;
	}
	else
	{
		if (EMDL::isDouble(label))
		{
			double v;
			if(!getValue(label, v, objectID)) return false;

			ScopedCNumericLocale c_loc_guard;
			if ((ABS(v) > 0. && ABS(v) < 0.001) || ABS(v) > 100000.)
			{
				if (v < 0.)
				{
					snprintf(buffer,13, "%12.5e", v);
				}
				else
				{
					snprintf(buffer,13, "%12.6e", v);
				}
			}
			else
			{
				if (v < 0.)
				{
					snprintf(buffer,13, "%12.5f", v);
				}
				else
				{
					snprintf(buffer,13, "%12.6f", v);
				}
			}
		}
		else if (EMDL::isInt(label))
		{
			long v;
			if (!getValue(label, v, objectID)) return false;
			snprintf(buffer,13, "%12ld", v);
		}
		else if (EMDL::isBool(label))
		{
			bool v;
			if (!getValue(label, v, objectID)) return false;
			snprintf(buffer,13, "%12d", (int)v);
		}
		else if (EMDL::isIntVector(label))
		{
			std::vector<int> v;
			getValue(label, v, objectID);

			if (v.size() == 0)
			{
				value = "[]";
			}
			else
			{
				std::stringstream sts;
				sts.imbue(std::locale::classic());

				sts << std::setprecision(12);
				sts << '[';

				for (int i = 0; i < v.size()-1; i++)
				{
					sts << v[i] << ',';
				}

				sts << v[v.size()-1] << ']';

				value = sts.str();
			}
			return true;
		}
		else if (EMDL::isDoubleVector(label))
		{
			std::vector<double> v;
			getValue(label, v, objectID);

			if (v.size() == 0)
			{
				value = "[]";
			}
			else
			{
				std::stringstream sts;
				sts.imbue(std::locale::classic());

				sts << std::setprecision(12);
				sts << '[';

				for (int i = 0; i < v.size()-1; i++)
				{
					sts << v[i] << ',';
				}

				sts << v[v.size()-1] << ']';

				value = sts.str();
			}
			return true;
		}

		std::string tt(buffer);
		value = tt;

		return true;
	}
}

int MetaDataTable::getInt(EMDLabel label, long objectID) const
{
	int out = 0;
	getValue(label, out, objectID);
	return out;
}

int MetaDataTable::getIntMinusOne(EMDLabel label, long objectID) const
{
	return getInt(label, objectID) - 1;
}

RFLOAT MetaDataTable::getRfloat(EMDLabel label, long objectID) const
{
	RFLOAT out = 0.f;
	getValue(label, out, objectID);
	return out;
}

RFLOAT MetaDataTable::getDouble(EMDLabel label, long objectID) const
{
	return (double) getRfloat(label, objectID);
}

RFLOAT MetaDataTable::getAngleInRad(EMDLabel label, long objectID) const
{
	return DEG2RAD(getDouble(label, objectID));
}

bool MetaDataTable::getBool(EMDLabel label, long objectID) const
{
	bool out = false;
	getValue(label, out, objectID);
	return out;
}

std::string MetaDataTable::getString(EMDLabel label, long objectID) const
{
	std::string out = "";
	getValue(label, out, objectID);
	return out;
}

std::vector<int> MetaDataTable::getIntVector(EMDLabel label, long objectID) const
{
	std::vector<int> out(0);
	getValue(label, out, objectID);
	return out;
}

std::vector<double> MetaDataTable::getDoubleVector(EMDLabel label, long objectID) const
{
	std::vector<double> out(0);
	getValue(label, out, objectID);
	return out;
}

bool MetaDataTable::setUnknownValue(int labelPosition, const std::string &value)
{
	long offset = unknownLabelPosition2Offset[labelPosition];
	if (offset < 0) REPORT_ERROR("MetaDataTable::setValueFromString BUG: offset should not be negative here....");

	if (offset > -1)
	{
		objects[current_objectID]->unknowns[offset] = value;
		return true;
	}
	else
	{
		return false;
	}
}

bool MetaDataTable::setValueFromString(
		EMDLabel label, const std::string &value, long int objectID)
{
	if (EMDL::isString(label))
	{
		return setValue(label, value, objectID);
	}
	else if (EMDL::isDouble(label))
	{
		return setValue(label, parseDoubleToken(value.data(), value.size()), objectID);
	}
	else if (EMDL::isInt(label))
	{
		return setValue(label, parseLongToken(value.data(), value.size()), objectID);
	}
	else if (EMDL::isBool(label))
	{
		return setValue(label, parseBoolToken(value.data(), value.size()), objectID);
	}
	else if (EMDL::isIntVector(label))
	{
		std::vector<int> v;
		v.reserve(32);
		parseIntVecToken(value.data(), value.size(), v);
		return setValue(label, v, objectID);
	}
	else if (EMDL::isDoubleVector(label))
	{
		std::vector<double> v;
		v.reserve(32);
		parseDoubleVecToken(value.data(), value.size(), v);
		return setValue(label, v, objectID);
	}

	REPORT_ERROR("Logic error: should not happen");
	return false;
}

// comparators used for sorting

struct MdDoubleComparator
{
	MdDoubleComparator(long index) : index(index) {}

	bool operator()(MetaDataContainer *lh, MetaDataContainer *rh) const
	{
		return lh->doubles[index] < rh->doubles[index];
	}

	long index;
};

struct MdIntComparator
{
	MdIntComparator(long index) : index(index) {}

	bool operator()(MetaDataContainer *lh, MetaDataContainer *rh) const
	{
		return lh->ints[index] < rh->ints[index];
	}

	long index;
};

struct MdStringComparator
{
	MdStringComparator(long index) : index(index) {}

	bool operator()(MetaDataContainer *lh, MetaDataContainer *rh) const
	{
		return lh->strings[index] < rh->strings[index];
	}

	long index;
};

struct MdStringAfterAtComparator
{
	MdStringAfterAtComparator(long index) : index(index) {}

	bool operator()(MetaDataContainer *lh, MetaDataContainer *rh) const
	{
		std::string slh = lh->strings[index];
		std::string srh = rh->strings[index];
		slh = slh.substr(slh.find("@")+1);
		srh = srh.substr(srh.find("@")+1);
		return slh < srh;
	}

	long index;
};

struct MdStringBeforeAtComparator
{
	MdStringBeforeAtComparator(long index) : index(index) {}

	bool operator()(MetaDataContainer *lh, MetaDataContainer *rh) const
	{
		std::string slh = lh->strings[index];
		std::string srh = rh->strings[index];
		slh = slh.substr(0, slh.find("@"));
		srh = srh.substr(0, srh.find("@"));
		std::stringstream stslh, stsrh;
		stslh << slh;
		stsrh << srh;
		long ilh, irh;
		stslh >> ilh;
		stsrh >> irh;

		return ilh < irh;
	}

	long index;
};

void MetaDataTable::sort(EMDLabel name, bool do_reverse, bool only_set_index, bool do_random)
{
	if (do_random)
	{
		srand (time(NULL));			  /* initialize random seed: */
	}
	else if (!EMDL::isNumber(name))
	{
		REPORT_ERROR("MetadataTable::sort%% ERROR: can only sorted numbers");
	}

	std::vector<std::pair<double,long int> > vp;
	vp.reserve(objects.size());
	long int i = 0;

	FOR_ALL_OBJECTS_IN_METADATA_TABLE(*this)
	{
		double dval;
		if (do_random)
		{
			dval = (double)rand();
		}
		else if (EMDL::isInt(name))
		{
			long val;
			getValue(name, val);
			dval = (double) val;
		}
		else // EMDL::isDouble(name)
		{
			getValue(name, dval);
		}

		vp.push_back(std::make_pair(dval, i));
		i++;
	}

	std::sort(vp.begin(), vp.end());
	if (do_reverse && !do_random)
		std::reverse(vp.begin(), vp.end());

	if (only_set_index)
	{
		// Add an extra column with the sorted position of each entry
		for (long j = 0; j < vp.size(); j++)
		{
			(*this).setValue(EMDL_SORTED_IDX, j, vp[j].second);
		}
	}
	else
	{
		// Change the actual order in the MetaDataTable
		std::vector<MetaDataContainer*> objs(objects.size());

		for (long j = 0; j < vp.size(); j++)
		{
			objs[j] = objects[vp[j].second];
		}

		objects = objs;
	}
	// reset pointer to the beginning of the table
	firstObject();
}

void MetaDataTable::newSort(const EMDLabel label, bool do_reverse, bool do_sort_after_at, bool do_sort_before_at)
{
	if (EMDL::isString(label))
	{
		if (do_sort_after_at)
		{
			std::stable_sort(objects.begin(), objects.end(),
							 MdStringAfterAtComparator(label2offset[label]));
		}
		else if (do_sort_before_at)
		{
			std::stable_sort(objects.begin(), objects.end(),
							 MdStringBeforeAtComparator(label2offset[label]));
		}
		else
		{
			std::stable_sort(objects.begin(), objects.end(), MdStringComparator(label2offset[label]));
		}
	}
	else if (EMDL::isDouble(label))
	{
		std::stable_sort(objects.begin(), objects.end(), MdDoubleComparator(label2offset[label]));
	}
	else if (EMDL::isInt(label))
	{
		std::stable_sort(objects.begin(), objects.end(), MdIntComparator(label2offset[label]));
	}
	else
	{
		REPORT_ERROR("Cannot sort this label: " + EMDL::label2Str(label));
	}

	if (do_reverse)
	{
		std::reverse(objects.begin(), objects.end());
	}
}

// Will be removed in 3.2
bool MetaDataTable::labelExists(EMDLabel name) const
{
	return containsLabel(name);
}

bool MetaDataTable::containsLabel(const EMDLabel label, std::string unknownLabel) const
{
	if (label != EMDL_UNKNOWN_LABEL)
	{
		if (label < 0 || label >= EMDL_LAST_LABEL)
			return false;
		return (label2offset[label] >= 0);
	}

	for (size_t i = 0; i < activeLabels.size(); i++)
	{
		if (activeLabels[i] == EMDL_UNKNOWN_LABEL && getUnknownLabelNameAt(i) == unknownLabel)
			return true;
	}

	return false;
}

std::vector<EMDLabel> MetaDataTable::getActiveLabels() const
{
	return activeLabels;
}

void MetaDataTable::deactivateLabel(EMDLabel label, std::string unknownLabel)
{
	bool modified = false;
	for (int i = 0; i < activeLabels.size(); i++)
	{
		if (activeLabels[i] == label &&
		    (label != EMDL_UNKNOWN_LABEL || unknownLabelNames[unknownLabelPosition2Offset[i]] == unknownLabel))
		{
			activeLabels.erase(activeLabels.begin() + i);
			unknownLabelPosition2Offset.erase(unknownLabelPosition2Offset.begin() + i);

			if (label != EMDL_UNKNOWN_LABEL)
				label2offset[label] = -1;
			modified = true;
		}
	}
	if (modified)
	{
		schema_id = nextSchemaId();
		cached_src_schema_id = 0;
		cached_my_schema_id = 0;
		cached_same_layout = false;
	}
}

void MetaDataTable::addLabel(EMDLabel label, std::string unknownLabel)
{
	if (label >= EMDL_LAST_LABEL)
		REPORT_ERROR(std::string("MetaDataTable::addLabel: unrecognised label: ") + EMDL::label2Str(label));
	if (label == EMDL_UNKNOWN_LABEL && unknownLabel == "")
		REPORT_ERROR("MetaDataTable::addLabel: unknownLabel is empty");

	if (label2offset[label] < 0 || label == EMDL_UNKNOWN_LABEL) // keep pushing the same unknown label...
	{
		long id;

		if (EMDL::isDouble(label))
		{
			id = doubleLabels;

			for (long i = 0; i < objects.size(); i++)
			{
				objects[i]->doubles.push_back(0);
			}

			doubleLabels++;
		}
		else if (EMDL::isInt(label))
		{
			id = intLabels;

			for (long i = 0; i < objects.size(); i++)
			{
				objects[i]->ints.push_back(0);
			}

			intLabels++;
		}
		else if (EMDL::isBool(label))
		{
			id = boolLabels;

			for (long i = 0; i < objects.size(); i++)
			{
				objects[i]->bools.push_back(false);
			}

			boolLabels++;
		}
		else if (EMDL::isString(label))
		{
			id = stringLabels;

			for (long i = 0; i < objects.size(); i++)
			{
				objects[i]->strings.push_back("empty");
			}

			stringLabels++;
		}
		else if (EMDL::isIntVector(label))
		{
			id = intVectorLabels;

			for (long i = 0; i < objects.size(); i++)
			{
				objects[i]->intVectors.push_back(std::vector<int>());
			}

			intVectorLabels++;
		}
		else if (EMDL::isDoubleVector(label))
		{
			id = doubleVectorLabels;

			for (long i = 0; i < objects.size(); i++)
			{
				objects[i]->doubleVectors.push_back(std::vector<double>());
			}

			doubleVectorLabels++;
		}
		else if (EMDL::isUnknown(label))
		{
			id = unknownLabels;

			for (long i = 0; i < objects.size(); i++)
			{
				objects[i]->unknowns.push_back("empty");
			}

			unknownLabelNames.push_back(unknownLabel);
			unknownLabels++;
		}

		activeLabels.push_back(label);
		unknownLabelPosition2Offset.push_back(EMDL::isUnknown(label) ? id : -1);

		label2offset[label] = id;
		schema_id = nextSchemaId();
		cached_src_schema_id = 0;
		cached_my_schema_id = 0;
		cached_same_layout = false;
	}
}

void MetaDataTable::addMissingLabels(const MetaDataTable* mdt)
{
	for (long i = 0; i < mdt->activeLabels.size(); i++)
	{
		EMDLabel l = mdt->activeLabels[i];

		if (l == EMDL_UNKNOWN_LABEL)
		{
			std::string unknownLabel = mdt->getUnknownLabelNameAt(i);
			if (!containsLabel(l, unknownLabel))
				addLabel(l, unknownLabel);
		}
		else if (label2offset[l] < 0)
		{
			addLabel(l);
		}
	}
}

void MetaDataTable::append(const MetaDataTable& mdt)
{
	if (activeLabels.size() == 0)
	{
		// If the current one is empty, add missing labels and append the new one:
		addMissingLabels(&mdt);
	}
	else
	{
		// If the current one is not-empty, check all labels are the same before appending. Otherwise, raise error
		if (!compareLabels(*this, mdt))
			REPORT_ERROR("ERROR in appending metadata tables with not the same columns!");
	}

	// Now append (use geometric capacity growth so repeated per-micrograph appends are O(N), not O(M*N))
	const size_t needed = objects.size() + (size_t)mdt.numberOfObjects();
	if (needed > objects.capacity())
	{
		const size_t grown = objects.capacity() * 2;
		objects.reserve(needed > grown ? needed : grown);
	}
	const bool fast_same_layout = hasSameStorageLayout(&mdt);
	if (fast_same_layout)
	{
		for (size_t i = 0; i < mdt.objects.size(); i++)
		{
			MetaDataContainer *copy = new MetaDataContainer(*(mdt.objects[i]));
			copy->table = this;
			objects.push_back(copy);
		}
	}
	else
	{
		for (long i = 0; i < mdt.objects.size(); i++)
		{
			objects.push_back(new MetaDataContainer(
				this, doubleLabels, intLabels, boolLabels, stringLabels, intVectorLabels, doubleVectorLabels, unknownLabels));

			setObjectUnsafe(mdt.getObject(i), objects.size() - 1);
		}
	}

	// reset pointer to the beginning of the table
	firstObject();
}


MetaDataContainer* MetaDataTable::getObject(long objectID) const
{
	if (objectID < 0) objectID = current_objectID;

	checkObjectID(objectID,  "MetaDataTable::getObject");

	return objects[objectID];
}

void MetaDataTable::setObject(MetaDataContainer* data, long objectID)
{
	if (objectID < 0) objectID = current_objectID;

	checkObjectID(objectID,  "MetaDataTable::setObject");
	if (hasSameStorageLayout(data->table))
	{
		MetaDataContainer *obj = objects[objectID];
		if (obj != data)
		{
			obj->doubles = data->doubles;
			obj->ints = data->ints;
			obj->bools = data->bools;
			obj->strings = data->strings;
			obj->intVectors = data->intVectors;
			obj->doubleVectors = data->doubleVectors;
			obj->unknowns = data->unknowns;
		}
		return;
	}
	addMissingLabels(data->table);

	setObjectUnsafe(data, objectID);
}

void MetaDataTable::setValuesOfDefinedLabels(MetaDataContainer* data, long objectID)
{
	if (objectID < 0) objectID = current_objectID;

	checkObjectID(objectID,  "MetaDataTable::setValuesOfDefinedLabels");

	setObjectUnsafe(data, objectID);
}

void MetaDataTable::reserve(size_t capacity)
{
	objects.reserve(capacity);
}

void MetaDataTable::setObjectUnsafe(MetaDataContainer* data, long objectID)
{
	MetaDataContainer* obj = objects[objectID];

	for (long i = 0; i < data->table->activeLabels.size(); i++)
	{
		EMDLabel label = data->table->activeLabels[i];

		if (label != EMDL_UNKNOWN_LABEL)
		{
			long myOff = label2offset[label];
			long srcOff = data->table->label2offset[label];

			if (myOff < 0) continue;

			if (EMDL::isDouble(label))
			{
				obj->doubles[myOff] = data->doubles[srcOff];
			}
			else if (EMDL::isInt(label))
			{
				obj->ints[myOff] = data->ints[srcOff];
			}
			else if (EMDL::isBool(label))
			{
				obj->bools[myOff] = data->bools[srcOff];
			}
			else if (EMDL::isString(label))
			{
				obj->strings[myOff] = data->strings[srcOff];
			}
            else if (EMDL::isIntVector(label))
            {
                obj->intVectors[myOff] = data->intVectors[srcOff];
            }
			else if (EMDL::isDoubleVector(label))
			{
				obj->doubleVectors[myOff] = data->doubleVectors[srcOff];
			}
		}
		else
		{
			std::string unknownLabel = data->table->getUnknownLabelNameAt(i);
			long srcOff = data->table->unknownLabelPosition2Offset[i];
			long myOff = -1;

			for (int j = 0; j < unknownLabelNames.size(); j++)
			{
				if (unknownLabelNames[j] == unknownLabel)
				{
					myOff = j;
					break;
				}
			}

			if (myOff < 0)
				REPORT_ERROR("MetaDataTable::setObjectUnsafe: logic error. cannot find srcOff.");

			obj->unknowns[myOff] = data->unknowns[srcOff];
		}
	}
}

void MetaDataTable::addObject()
{
	objects.push_back(new MetaDataContainer(
		this, doubleLabels, intLabels, boolLabels, stringLabels, intVectorLabels, doubleVectorLabels, unknownLabels));

	current_objectID = objects.size()-1;
}

void MetaDataTable::addObject(MetaDataContainer* data)
{
	if (hasSameStorageLayout(data->table))
	{
		MetaDataContainer *copy = new MetaDataContainer(*data);
		copy->table = this;
		objects.push_back(copy);
		current_objectID = objects.size() - 1;
		return;
	}

	objects.push_back(new MetaDataContainer(
		this, doubleLabels, intLabels, boolLabels, stringLabels, intVectorLabels, doubleVectorLabels, unknownLabels));

	setObject(data, objects.size()-1);
	current_objectID = objects.size()-1;
}

void MetaDataTable::addValuesOfDefinedLabels(MetaDataContainer* data)
{
	objects.push_back(new MetaDataContainer(
		this, doubleLabels, intLabels, boolLabels, stringLabels, intVectorLabels, doubleVectorLabels, unknownLabels));

	setValuesOfDefinedLabels(data, objects.size()-1);
	current_objectID = objects.size()-1;
}

void MetaDataTable::removeObject(long objectID)
{
	long i = (objectID < 0) ? current_objectID : objectID;

	checkObjectID(i, "MetaDataTable::removeObject");

	delete objects[i];
	objects.erase(objects.begin() + i);

	current_objectID = objects.size() - 1;
}

long int MetaDataTable::firstObject()
{
	current_objectID = 0;
	return 0;
}

long int MetaDataTable::nextObject()
{
	current_objectID++;

	if (current_objectID >= objects.size())
	{
		return NO_MORE_OBJECTS;
	}
	else
	{
		return current_objectID;
	}
}

long int MetaDataTable::goToObject(long int objectID)
{
	checkObjectID(objectID, "MetaDataTable::goToObject");

	current_objectID = objectID;
	return current_objectID;
}

long int MetaDataTable::readStarLoop(std::ifstream& in, bool do_only_count)
{
	setIsList(false);

	// Read column labels
	int labelPosition = 0;
	std::string line, token;
	bool have_first_data_line = false;

	// First read all the column labels
	while (getline(in, line, '\n'))
	{
		line = simplify(line);
		// TODO: handle comments...
		if (line[0] == '#' || line[0] == '\0' || line[0] == ';')
			continue;

		if (line[0] == '_') // label definition line
		{
			// Only take string from "_" until "#" (or end of line if no "#N")
			size_t pos0 = line.find('_');
			size_t pos1 = line.find('#');
			if (pos1 == std::string::npos)
				token = line.substr(pos0 + 1);
			else if (pos1 > pos0 + 1 && line[pos1 - 1] == ' ')
				token = line.substr(pos0 + 1, pos1 - pos0 - 2);
			else
				token = line.substr(pos0 + 1, pos1 - pos0 - 1);

			EMDLabel label = EMDL::str2Label(token);

			if (label == EMDL_UNDEFINED)
			{
				std::cerr << " + WARNING: will ignore (but maintain) values for the unknown label: " << token << std::endl;
				label = EMDL_UNKNOWN_LABEL;
			}

			addLabel(label, token);

			labelPosition++;
		}
		else // found first data line
		{
			have_first_data_line = true;
			break;
		}
	}

	if (!have_first_data_line)
		return 0;

	// Precompute column parsing plan once from the header
	enum ReadColKind : uint8_t
	{
		RC_DOUBLE,
		RC_INT,
		RC_BOOL,
		RC_STRING,
		RC_INT_VEC,
		RC_DOUBLE_VEC,
		RC_UNKNOWN
	};
	struct ReadColPlan
	{
		ReadColKind kind;
		long offset;
	};

	const int num_labels = static_cast<int>(activeLabels.size());
	std::vector<ReadColPlan> plan;
	plan.reserve(static_cast<size_t>(num_labels));
	for (int c = 0; c < num_labels; c++)
	{
		const EMDLabel l = activeLabels[c];
		if (l == EMDL_UNKNOWN_LABEL)
			plan.push_back({RC_UNKNOWN, unknownLabelPosition2Offset[c]});
		else if (EMDL::isDouble(l))
			plan.push_back({RC_DOUBLE, label2offset[l]});
		else if (EMDL::isInt(l))
			plan.push_back({RC_INT, label2offset[l]});
		else if (EMDL::isBool(l))
			plan.push_back({RC_BOOL, label2offset[l]});
		else if (EMDL::isString(l))
			plan.push_back({RC_STRING, label2offset[l]});
		else if (EMDL::isIntVector(l))
			plan.push_back({RC_INT_VEC, label2offset[l]});
		else if (EMDL::isDoubleVector(l))
			plan.push_back({RC_DOUBLE_VEC, label2offset[l]});
		else
			REPORT_ERROR("MetaDataTable::readStarLoop: unexpected label type.");
	}

	auto assignToken = [](MetaDataContainer *obj, const ReadColPlan &cp, const char *p, size_t len)
	{
		switch (cp.kind)
		{
			case RC_DOUBLE:
				obj->doubles[cp.offset] = parseDoubleToken(p, len);
				break;
			case RC_INT:
				obj->ints[cp.offset] = parseLongToken(p, len);
				break;
			case RC_BOOL:
				obj->bools[cp.offset] = parseBoolToken(p, len);
				break;
			case RC_STRING:
				obj->strings[cp.offset].assign(p, len);
				break;
			case RC_INT_VEC:
				parseIntVecToken(p, len, obj->intVectors[cp.offset]);
				break;
			case RC_DOUBLE_VEC:
				parseDoubleVecToken(p, len, obj->doubleVectors[cp.offset]);
				break;
			case RC_UNKNOWN:
				obj->unknowns[cp.offset].assign(p, len);
				break;
		}
	};

	if (!do_only_count && objects.empty())
		objects.reserve(1024);

	// Then fill the table (don't read another line until the one from above has been handled)
	bool is_first = true;
	long int nr_objects = 0;
	std::string value_buf;

	while (is_first || getline(in, line, '\n'))
	{
		is_first = false;

		// Fast path scan: if line has no quotes and no control chars other than '\t',
		// direct pointer tokenization is 100% identical to simplify() + nextTokenInSTAR().
		const char *data = line.data();
		const size_t n = line.size();
		bool needs_slow_norm = false;
		bool has_non_ws = false;
		for (size_t k = 0; k < n; k++)
		{
			const unsigned char ch = static_cast<unsigned char>(data[k]);
			if (ch == '\'' || ch == '"' || (ch < 0x20 && ch != '\t'))
			{
				needs_slow_norm = true;
				break;
			}
			if (ch != ' ' && ch != '\t')
				has_non_ws = true;
		}

		if (!needs_slow_norm)
		{
			if (!has_non_ws)
				break;

			nr_objects++;
			if (!do_only_count)
			{
				addObject();
				MetaDataContainer *obj = objects[current_objectID];

				size_t pos = 0;
				labelPosition = 0;
				while (pos < n)
				{
					while (pos < n && (data[pos] == ' ' || data[pos] == '\t'))
						pos++;
					if (pos >= n || data[pos] == '#')
						break;
					const size_t start = pos;
					while (pos < n && data[pos] != ' ' && data[pos] != '\t')
						pos++;
					if (labelPosition >= num_labels)
					{
						std::cerr << "Error in line: " << simplify(line) << std::endl;
						REPORT_ERROR("A line in the STAR file contains more columns than the number of labels.");
					}
					assignToken(obj, plan[labelPosition], data + start, pos - start);
					labelPosition++;
				}
				if (labelPosition < num_labels && num_labels > 2)
				{
					// For backward-compatibility for cases like "fn_mtf <empty>", don't die if num_labels == 2.
					std::cerr << "Error in line: " << simplify(line) << std::endl;
					REPORT_ERROR("A line in the STAR file contains fewer columns than the number of labels. Expected = " + integerToString(num_labels) + " Found = " + integerToString(labelPosition));
				}
			}
		}
		else
		{
			// Exact stock normalization + quoted-string tokenization fallback
			line = simplify(line);
			if (line[0] == '\0')
				break;

			nr_objects++;
			if (!do_only_count)
			{
				addObject();
				MetaDataContainer *obj = objects[current_objectID];

				int pos = 0;
				labelPosition = 0;
				while (nextTokenInSTAR(line, pos, value_buf))
				{
					if (labelPosition >= num_labels)
					{
						std::cerr << "Error in line: " << line << std::endl;
						REPORT_ERROR("A line in the STAR file contains more columns than the number of labels.");
					}
					assignToken(obj, plan[labelPosition], value_buf.data(), value_buf.size());
					labelPosition++;
				}
				if (labelPosition < num_labels && num_labels > 2)
				{
					// For backward-compatibility for cases like "fn_mtf <empty>", don't die if num_labels == 2.
					std::cerr << "Error in line: " << line << std::endl;
					REPORT_ERROR("A line in the STAR file contains fewer columns than the number of labels. Expected = " + integerToString(num_labels) + " Found = " + integerToString(labelPosition));
				}
			}
		}
	}

	return nr_objects;
}

bool MetaDataTable::readStarList(std::ifstream& in)
{
	setIsList(true);
	addObject();
	long int objectID = objects.size() - 1;

	std::string line, firstword, value;

	bool also_has_loop = false;

	// Read data and fill structures accordingly
	int labelPosition = 0;
	int lastGoodPos = in.tellg();

	while (getline(in, line, '\n'))
	{
		int pos = 0;
		// Ignore empty lines
		if (!nextTokenInSTAR(line, pos, firstword))
			continue;

		// Get label-value pairs
		if (firstword[0] == '_')
		{
			std::string token = firstword.substr(1); // get rid of leading underscore
			EMDLabel label = EMDL::str2Label(token);
			if (!nextTokenInSTAR(line, pos, value))
				REPORT_ERROR("MetaDataTable::readStarList: did not encounter a single word after "+firstword);

			if (label == EMDL_UNDEFINED)
			{
				label = EMDL_UNKNOWN_LABEL;
				addLabel(label, token);
				setUnknownValue(labelPosition, value);
				std::cerr << " + WARNING: will ignore (but maintain) values for the unknown label: " << token << std::endl;
			}
			else
			{
				addLabel(label);
				setValueFromString(label, value, objectID);
			}
			labelPosition++;

			lastGoodPos = in.tellg();
		}
		// Check whether there is a comment or an empty line
		else if (firstword[0] == '#' || firstword[0] == ';')
		{
			// TODO: handle comments?
			continue;
		}
		// Check whether a loop structure comes after this list
		else if (firstword.find("loop_") == 0)
		{
			also_has_loop = true;
			return also_has_loop;
		}
		// Check whether this data blocks ends (because a next one is there)
		else if (firstword.find("data_") == 0)
		{
			// Should I reverse the pointer one line?
			// - Yes, please!!   -- JZ

			in.seekg(lastGoodPos);
			return also_has_loop;
		}
	}
	// Reached the end of the file
	return also_has_loop;
}

long int MetaDataTable::readStar(std::ifstream& in, const std::string &name, bool do_only_count)
{
	std::string line, token, value;
	clear();
	bool also_has_loop;

	// Start reading the ifstream at the top
	in.seekg(0);

	// Set the version to 30000 by default, in case there is no version tag
	// (version tags were introduced in version 31000)
	version = 30000;

	// Proceed until the next data_ or _loop statement
	// The loop statement may be necessary for data blocks that have a list AND a table inside them
	while (getline(in, line, '\n'))
	{
		if (line.size() >= 2 && line[line.size() - 1] == '\r')
		{
			if (name != "") std::cerr << " table name= " << name << std::endl;
			std::cerr << " line= " << line << std::endl;
			REPORT_ERROR("RELION does not support CR+LF as a new line code. Didn't you edit a STAR file in Windows? Convert it to the UNIX style (LF only) by for example `dos2unix` command.");
		}

		trim(line);
		if (line.find("# version ") != std::string::npos)
		{
			token = line.substr(line.find("# version ") + std::string("# version ").length());

			std::istringstream sts(token);
			sts >> version;
		}

		// Find data_ lines
		if (line.find("data_") != std::string::npos)
		{
			token = line.substr(line.find("data_") + 5);
			// If a name has been given, only read data_thatname
			// Otherwise, just read the first data_ block
			if (name == "" || name == token)
			{
				setName(token);
				// Get the next item that starts with "_somelabel" or with "loop_"
				int current_pos = in.tellg();
				while (getline(in, line, '\n'))
				{
					if (line.find("loop_") != std::string::npos)
					{
						return readStarLoop(in, do_only_count);
					}
					else if (line[0] == '_')
					{
						// go back one line in the ifstream
						in.seekg(current_pos);
						also_has_loop = readStarList(in);
						return (also_has_loop) ? 0 : 1;
					}
				}
			}
		}
	}

	// Clear the eofbit so we can perform more actions on the stream.
	in.clear();

	return 0;
}

std::vector<MetaDataTable> MetaDataTable::readAll(const std::string &in, int expectedNumber, bool do_only_count)
{
	const size_t buf_sz = chooseReadBufferSize(in);
	std::unique_ptr<char[]> io_buf(new char[buf_sz]);
	std::ifstream ifs;
	ifs.rdbuf()->pubsetbuf(io_buf.get(), static_cast<std::streamsize>(buf_sz));
	ifs.open(in, std::ios_base::in);
	return readAll(ifs, expectedNumber, do_only_count);
}

std::vector<MetaDataTable> MetaDataTable::readAll(
		std::ifstream &in,
		int expectedNumber,
		bool do_only_count)
{
	std::vector<MetaDataTable> out(0);
	out.reserve(expectedNumber);

	std::string line;

	// Start reading the ifstream at the top
	in.seekg(0);

	// Set the version to 30000 by default, in case there is no version tag
	// (version tags were introduced in version 31000)
	int version = 30000;

	// Proceed until the next data_ or _loop statement
	// The loop statement may be necessary for data blocks that have a list AND a table inside them
	while (getline(in, line, '\n'))
	{
		trim(line);

		if (line.find("# version ") != std::string::npos)
		{
			std::string versionStr = line.substr(line.find("# version ") + std::string("# version ").length());

			std::istringstream sts(versionStr);
			sts >> version;
		}

		// Find data_ lines
		if (line.find("data_") != std::string::npos)
		{
			std::string nameStr = line.substr(line.find("data_") + 5);

			out.push_back(MetaDataTable());
			MetaDataTable& mdt = out[out.size()-1];

			mdt.setName(nameStr);

			int current_pos = in.tellg();

			while (getline(in, line, '\n'))
			{
				if (line.find("loop_") != std::string::npos)
				{
					mdt.readStarLoop(in, do_only_count);
					break;
				}
				else if (line[0] == '_')
				{
					// go back one line in the ifstream
					in.seekg(current_pos);
					bool also_has_loop = mdt.readStarList(in);
					break;
				}
			}
		}
	}

	return out;
}
long int MetaDataTable::read(const FileName &filename, const std::string &name, bool do_only_count)
{

	// Clear current table
	clear();

	// Check for an :star extension
	FileName fn_read = filename.removeFileFormat();

	const size_t buf_sz = chooseReadBufferSize(fn_read);
	std::unique_ptr<char[]> io_buf(new char[buf_sz]);
	std::ifstream in;
	in.rdbuf()->pubsetbuf(io_buf.get(), static_cast<std::streamsize>(buf_sz));
	in.open(fn_read.data(), std::ios_base::in);

	if (in.fail())
	{
		REPORT_ERROR( (std::string) "MetaDataTable::read: File " + fn_read + " does not exist" );
	}

	const long int ret = readStar(in, name, do_only_count);

	in.close();

	// Go to the first object
	firstObject();

	return ret;
}

void MetaDataTable::write(std::ostream& out) const
{
	// Only write tables that have something in them
	if (isEmpty())
	{
		return;
	}

	if (version >= 30000)
	{
		out << "\n";
		out << "# version " << getCurrentVersion() <<"\n";
	}

	out << "\n";
	out << "data_" << getName() <<"\n";

	if (containsComment())
	{
		out << "# "<< comment << "\n";
	}

	out << "\n";

	if (!isList)
	{
		// Write loop header structure
		out << "loop_ \n";

		for (long i = 0, n_printed = 1; i < activeLabels.size(); i++)
		{
			EMDLabel l = activeLabels[i];
			if (l == EMDL_UNKNOWN_LABEL)
			{
				out << "_" << getUnknownLabelNameAt(i) << " #" << (n_printed++) << " \n";
			}
			else if (l != EMDL_COMMENT && l != EMDL_SORTED_IDX) // EMDL_SORTED_IDX is only for internal use, never write it out!
			{
				out << "_" << EMDL::label2Str(l) << " #" << (n_printed++) << " \n";
			}
		}

		// Write actual data block using precomputed column plan & flat 4 MiB chunk buffer
		enum ColKind { COL_DOUBLE, COL_INT, COL_BOOL, COL_STRING, COL_UNKNOWN, COL_OTHER, COL_COMMENT };
		struct ColPlan
		{
			EMDLabel label;
			ColKind kind;
			long offset;
		};
		std::vector<ColPlan> plan;
		plan.reserve(activeLabels.size());
		long comment_offset = -1;
		for (long i = 0; i < (long)activeLabels.size(); i++)
		{
			EMDLabel l = activeLabels[i];
			if (l == EMDL_COMMENT)
			{
				comment_offset = label2offset[l];
				continue;
			}
			if (l == EMDL_SORTED_IDX)
				continue;
			if (l == EMDL_UNKNOWN_LABEL)
			{
				plan.push_back({l, COL_UNKNOWN, unknownLabelPosition2Offset[i]});
			}
			else if (EMDL::isDouble(l))
			{
				plan.push_back({l, COL_DOUBLE, label2offset[l]});
			}
			else if (EMDL::isInt(l))
			{
				plan.push_back({l, COL_INT, label2offset[l]});
			}
			else if (EMDL::isBool(l))
			{
				plan.push_back({l, COL_BOOL, label2offset[l]});
			}
			else if (EMDL::isString(l))
			{
				plan.push_back({l, COL_STRING, label2offset[l]});
			}
			else
			{
				plan.push_back({l, COL_OTHER, -1});
			}
		}

		auto formatRowRange = [&](long int row_begin, long int row_end, std::string &dst)
		{
			ScopedCNumericLocale c_loc_guard;
			std::string tmp_str;
			char num_buf[32];
			auto appendPadded = [&](const char *s, size_t len)
			{
				if (len < 10)
					dst.append(10 - len, ' ');
				dst.append(s, len);
				dst.push_back(' ');
			};

			for (long int idx = row_begin; idx < row_end; idx++)
			{
				const MetaDataContainer *obj = objects[idx];
				for (size_t c = 0; c < plan.size(); c++)
				{
					const ColPlan &cp = plan[c];
					switch (cp.kind)
					{
						case COL_DOUBLE:
						{
							const double v = obj->doubles[cp.offset];
							int n;
							if ((ABS(v) > 0. && ABS(v) < 0.001) || ABS(v) > 100000.)
								n = snprintf(num_buf, 13, (v < 0.) ? "%12.5e" : "%12.6e", v);
							else
								n = snprintf(num_buf, 13, (v < 0.) ? "%12.5f" : "%12.6f", v);
							const size_t len = (n > 0) ? (size_t)std::min(n, 12) : 0;
							appendPadded(num_buf, len);
							break;
						}
						case COL_INT:
						{
							const long v = obj->ints[cp.offset];
							int n = snprintf(num_buf, 13, "%12ld", v);
							const size_t len = (n > 0) ? (size_t)std::min(n, 12) : 0;
							appendPadded(num_buf, len);
							break;
						}
						case COL_BOOL:
						{
							const int v = obj->bools[cp.offset] ? 1 : 0;
							int n = snprintf(num_buf, 13, "%12d", v);
							const size_t len = (n > 0) ? (size_t)std::min(n, 12) : 0;
							appendPadded(num_buf, len);
							break;
						}
						case COL_STRING:
						{
							tmp_str = obj->strings[cp.offset];
							escapeStringForSTAR(tmp_str);
							appendPadded(tmp_str.data(), tmp_str.size());
							break;
						}
						case COL_UNKNOWN:
						{
							tmp_str = obj->unknowns[cp.offset];
							escapeStringForSTAR(tmp_str);
							appendPadded(tmp_str.data(), tmp_str.size());
							break;
						}
						case COL_OTHER:
						{
							tmp_str.clear();
							getValueToString(cp.label, tmp_str, idx, true);
							appendPadded(tmp_str.data(), tmp_str.size());
							break;
						}
						default:
							break;
					}
				}

				if (comment_offset >= 0 && !obj->strings[comment_offset].empty())
				{
					dst.append("# ");
					dst.append(obj->strings[comment_offset]);
				}
				dst.push_back('\n');
			}
		};

		const long int n_rows = (long int)objects.size();
		int par_threads = 1;
#ifdef _OPENMP
		if (n_rows >= 10000 && !omp_in_parallel())
		{
			par_threads = std::min(omp_get_max_threads(), 8);
		}
#endif

		if (par_threads > 1)
		{
			// Bounded-wave parallel ASCII formatting: <= 8 threads * 8192 rows (~16 MiB transient RAM)
			const long int chunk_rows = 8192;
			const long int wave_rows = chunk_rows * par_threads;
			std::vector<std::string> thr_bufs((size_t)par_threads);
			const size_t est_chunk_bytes = std::max<size_t>(4096, (size_t)chunk_rows * std::max<size_t>(1, plan.size()) * 16);
			for (int t = 0; t < par_threads; t++)
				thr_bufs[t].reserve(est_chunk_bytes);

			for (long int wave_start = 0; wave_start < n_rows; wave_start += wave_rows)
			{
				const long int wave_end = std::min(n_rows, wave_start + wave_rows);
				const int active_chunks = (int)((wave_end - wave_start + chunk_rows - 1) / chunk_rows);

				#pragma omp parallel for schedule(static, 1) num_threads(par_threads)
				for (int c = 0; c < active_chunks; c++)
				{
					const long int r0 = wave_start + (long int)c * chunk_rows;
					const long int r1 = std::min(wave_end, r0 + chunk_rows);
					thr_bufs[c].clear();
					formatRowRange(r0, r1, thr_bufs[c]);
				}

				for (int c = 0; c < active_chunks; c++)
				{
					if (!thr_bufs[c].empty())
						out.write(thr_bufs[c].data(), (std::streamsize)thr_bufs[c].size());
				}
			}
			// Finish table with a white-line
			out.write(" \n", 2);
		}
		else
		{
			const size_t flush_thresh = (4ULL << 20);
			std::string out_buf;
			out_buf.reserve(std::min<size_t>(flush_thresh + 65536, std::max<size_t>(4096, objects.size() * plan.size() * 16)));

			const long int batch_rows = 4096;
			for (long int r0 = 0; r0 < n_rows; r0 += batch_rows)
			{
				const long int r1 = std::min(n_rows, r0 + batch_rows);
				formatRowRange(r0, r1, out_buf);
				if (out_buf.size() >= flush_thresh)
				{
					out.write(out_buf.data(), (std::streamsize)out_buf.size());
					out_buf.clear();
				}
			}
			// Finish table with a white-line
			out_buf.append(" \n");
			out.write(out_buf.data(), (std::streamsize)out_buf.size());
		}

	}
	else // isList
	{
		// Get first object. In this case (row format) there is a single object
		std::string entryComment = "";
		int maxWidth=10;

		for (long i = 0; i < activeLabels.size(); i++)
		{
			EMDLabel l = activeLabels[i];

			if (l != EMDL_COMMENT && l != EMDL_UNKNOWN_LABEL)
			{
				int w = EMDL::label2Str(l).length();
				if (w > maxWidth) maxWidth = w;
			}
			else if (l == EMDL_UNKNOWN_LABEL)
			{
				int w = getUnknownLabelNameAt(i).length();
				if (w > maxWidth) maxWidth = w;
			}
			else
			{
				getValue(EMDL_COMMENT, entryComment, 0);
			}
		}

		for (long i = 0; i < activeLabels.size(); i++)
		{
			EMDLabel l = activeLabels[i];

			if (l == EMDL_UNKNOWN_LABEL)
			{
				std::string labelName = getUnknownLabelNameAt(i);
				int w = labelName.length();
				out << "_" << labelName << std::setw(12 + maxWidth - w) << " " << objects[0]->unknowns[unknownLabelPosition2Offset[i]] << "\n";
			}
			else if (l != EMDL_COMMENT)
			{
				int w = EMDL::label2Str(l).length();
				out << "_" << EMDL::label2Str(l) << std::setw(12 + maxWidth - w) << " ";

				std::string val;
				getValueToString(l, val, 0, true); // escape=true
				out << val << "\n";
			}
		}
		if (entryComment != std::string(""))
		{
			out << "# " << entryComment << "\n";
		}

		// End a data block with a white line
		out << " \n";
	}
}

void MetaDataTable::write(const FileName &fn_out) const
{
	constexpr size_t kMinBuf = 64ULL << 10; // 64 KiB
	constexpr size_t kMaxBuf = 4ULL << 20;  // 4 MiB
	const size_t n_obj = objects.size();
	const size_t n_lbl = activeLabels.size();
	size_t est_bytes = kMaxBuf;
	if (n_obj == 0 || n_lbl == 0)
	{
		est_bytes = kMinBuf;
	}
	else if (n_obj <= kMaxBuf / 16ULL / n_lbl)
	{
		est_bytes = n_obj * n_lbl * 16ULL + 4096ULL;
	}
	const size_t buf_sz = std::max(kMinBuf, std::min(kMaxBuf, est_bytes));
	std::unique_ptr<char[]> io_buf(new char[buf_sz]);
	std::ofstream  fh;
	fh.rdbuf()->pubsetbuf(io_buf.get(), static_cast<std::streamsize>(buf_sz));
	FileName fn_tmp = neon_env::uniqueTmpPath(fn_out);
	fh.open((fn_tmp).c_str(), std::ios::out);
	if (!fh)
		REPORT_ERROR( (std::string)"MetaDataTable::write: cannot write to file: " + fn_out);
//	fh << "# RELION; version " << g_RELION_VERSION << std::endl;
	write(fh);
	fh.flush();
	fh.close();
	if (!fh)
	{
		const int err = errno;
		std::remove(fn_tmp.c_str());
		REPORT_ERROR((std::string)"MetaDataTable::write: failed writing file: " + fn_out + " (" + std::strerror(err) + ")");
	}
	// Rename to prevent errors with programs in pipeliner reading in incomplete STAR files
	if (std::rename(fn_tmp.c_str(), fn_out.c_str()) != 0)
	{
		const int err = errno;
		std::remove(fn_tmp.c_str());
		REPORT_ERROR((std::string)"MetaDataTable::write: failed renaming " + fn_tmp + " to " + fn_out + " (" + std::strerror(err) + ")");
	}

}

void MetaDataTable::columnHistogram(EMDLabel label, std::vector<RFLOAT> &histX, std::vector<RFLOAT> &histY,
		int verb, CPlot2D *plot2D,
		long int nr_bin, RFLOAT hist_min, RFLOAT hist_max,
		bool do_fractional_instead, bool do_cumulative_instead)
{
	if (!containsLabel(label))
		REPORT_ERROR("ERROR: The column specified is not present in the MetaDataTable.");

	std::vector<RFLOAT> values;
	FOR_ALL_OBJECTS_IN_METADATA_TABLE(*this)
	{
		RFLOAT val;
		if (EMDL::isDouble(label))
		{
			getValue(label, val);
		}
		else if (EMDL::isInt(label))
		{
			long aux;
			getValue(label, aux);
			val = aux;
		}
		else if (EMDL::isBool(label))
		{
			bool aux;
			getValue(label, aux);
			val = aux ? 1 : 0;
		}
		else
		{
			REPORT_ERROR("Cannot use --stat_column for this type of column");
		}
		values.push_back(val);
	}


	std::string title = EMDL::label2Str(label);
	histogram(values, histX, histY, verb, title, plot2D, nr_bin, hist_min, hist_max, do_fractional_instead, do_cumulative_instead);
}

void MetaDataTable::histogram(std::vector<RFLOAT> &values, std::vector<RFLOAT> &histX, std::vector<RFLOAT> &histY,
                              int verb, std::string title, CPlot2D *plot2D,
                              long int nr_bin, RFLOAT hist_min, RFLOAT hist_max,
                              bool do_fractional_instead, bool do_cumulative_instead)
{
	if (values.empty())
	{
		histX.clear();
		histY.clear();
		if (verb > 0)
			std::cout << "Number of items: 0" << std::endl;
		return;
	}

	double sum = 0, sumsq = 0;
	for (size_t i = 0, ilim = values.size(); i < ilim; i++)
	{
		RFLOAT value = values[i];
		sum += value;
		sumsq += value * value;
	}

	long long n_row = values.size();
	std::sort(values.begin(), values.end());
	sum /= n_row; sumsq /= n_row;

	if (verb > 0)
	{
		std::cout << "Number of items: " << n_row << std::endl;
		std::cout << "Min: " << values[0] << " Q1: " << values[n_row / 4];
		std::cout << " Median: " << values[n_row / 2] << " Q3: " << values[n_row * 3 / 4] << " Max: " << values[n_row - 1] << std::endl;
		std::cout << "Mean: " << sum << " Std: " << std::sqrt(sumsq - sum * sum) << std::endl;
	}

	RFLOAT iqr = values[n_row * 3 / 4] - values[n_row / 2];
	RFLOAT bin_width = 1;
	unsigned int bin_size = 1;

	// change bin parameters only when there are many values
	if (iqr != 0)
	{
		if (nr_bin <= 0)
		{
			hist_min = values[0];
			hist_max = values[n_row - 1];
			bin_width = 2 * iqr / std::pow(n_row, 1.0 / 3); // Freedman-Diaconis rule
			bin_size = (unsigned int)(std::ceil((hist_max - hist_min) / bin_width));
			if (bin_size > 5000) bin_size = 5000; // FIXME: Ad hoc upper limit to avoid using too much memory
		}
		else
		{
			if (!std::isfinite(hist_min) || hist_min == -LARGE_NUMBER) hist_min = values[0];
			if (!std::isfinite(hist_max) || hist_max == LARGE_NUMBER) hist_max = values[n_row - 1];
			bin_size = nr_bin;
		}
		bin_width = (hist_max - hist_min) / bin_size;
	}
	else
	{
		if (!std::isfinite(hist_min) || hist_min == -LARGE_NUMBER) hist_min = values[0];
		if (!std::isfinite(hist_max) || hist_max == LARGE_NUMBER) hist_max = values[n_row - 1];
	}

	bin_size += 2; // for -inf and +inf
	if (verb > 0) std::cout << "Bin size: " << bin_size << " width: " << bin_width << std::endl;

	std::vector<long> hist(bin_size);
	histY.resize(4*bin_size, 0.);
	histX.resize(4*bin_size, 0.);
	for (int i = 0; i < n_row; i++)
	{
		int ibin = (int)((values[i] - hist_min) / bin_width) + 1;
		if (ibin < 0) ibin = 0;
		if (ibin >= bin_size) ibin = bin_size - 1;
		hist[ibin]++;
	}

	long cum = 0;
	for (int i = 0; i < bin_size; i++)
	{
		if (i == 0)
		{
			if (verb > 0) std::cout << "[-INF, " << hist_min << "): ";
			histX[4*i]	 = hist_min - bin_width;
			histX[4*i+1] = hist_min - bin_width;
			histX[4*i+2] = hist_min;
			histX[4*i+3] = hist_min;
		}
		else if (i == bin_size - 1)
		{
			if (verb > 0) std::cout << "[" << hist_max << ", +INF]: ";
			histX[4*i]	 = hist_max;
			histX[4*i+1] = hist_max;
			histX[4*i+2] = hist_max + bin_width;
			histX[4*i+3] = hist_max + bin_width;
		}
		else
		{
			if (verb > 0) std::cout << "[" << (hist_min + bin_width * (i - 1)) << ", " << (hist_min + bin_width * i) << "): ";
			histX[4*i]	 = hist_min + bin_width * (i - 1);
			histX[4*i+1] = hist_min + bin_width * (i - 1);
			histX[4*i+2] = hist_min + bin_width * i;
			histX[4*i+3] = hist_min + bin_width * i;
		}

		cum += hist[i];
		if (do_fractional_instead) hist[i] = (100. * hist[i] / (float)n_row);
		else if (do_cumulative_instead) hist[i] = (100 * cum / (float)n_row);

		if (verb > 0) std::cout  << hist[i] << std::endl;

		histY[4*i+1] = histY[4*i+2] = hist[i];
		histY[4*i] = histY[4*i+3] = 0.;

	}
	histX[histX.size()-1] = histX[histX.size()-2];

	if (plot2D != NULL)
	{
		plot2D->SetTitle(" Histogram of " + title);
		plot2D->SetDrawLegend(false);
		plot2D->AddDataSet(histX, histY);
		plot2D->SetXAxisTitle(title);
		plot2D->SetYAxisTitle("# entries");
	}
}

void MetaDataTable::addToCPlot2D(CPlot2D *plot2D, EMDLabel xaxis, EMDLabel yaxis,
		double red, double green, double blue, double linewidth, std::string marker)
{
	CDataSet dataSet;
	if (marker=="")
	{
		dataSet.SetDrawMarker(false);
	}
	else
	{
		dataSet.SetDrawMarker(true);
		dataSet.SetMarkerSymbol(marker);
	}
	dataSet.SetLineWidth(linewidth);
	dataSet.SetDatasetColor(red, green, blue);
	dataSet.SetDatasetTitle(EMDL::label2Str(yaxis));

	double mydbl;
	long int myint;
	double xval, yval;
	for (long int idx = 0; idx < objects.size(); idx++)
	{
		if (xaxis == EMDL_UNDEFINED)
		{
			xval = idx+1;
		}
		else
		{
			if (xaxis < 0 || static_cast<size_t>(xaxis) >= label2offset.size())
				REPORT_ERROR("MetaDataTable::addToCPlot2D ERROR: invalid x-axis label");
			const long offx = label2offset[xaxis];
			if (offx < 0)
				REPORT_ERROR("MetaDataTable::addToCPlot2D ERROR: cannot find x-axis label");

			if (EMDL::isDouble(xaxis))
			{
				objects[idx]->getValue(offx, mydbl);
				xval = mydbl;
			}
			else if (EMDL::isInt(xaxis))
			{
				objects[idx]->getValue(offx, myint);
				xval = myint;
			}
			else
				REPORT_ERROR("MetaDataTable::addToCPlot2D ERROR: can only plot x-axis double, int or long int");
		}

		if (yaxis < 0 || static_cast<size_t>(yaxis) >= label2offset.size())
			REPORT_ERROR("MetaDataTable::addToCPlot2D ERROR: invalid y-axis label");
		const long offy = label2offset[yaxis];
		if (offy < 0)
			REPORT_ERROR("MetaDataTable::addToCPlot2D ERROR: cannot find y-axis label");

		if (EMDL::isDouble(yaxis))
		{
			objects[idx]->getValue(offy, mydbl);
			yval = mydbl;
		}
		else if (EMDL::isInt(yaxis))
		{
			objects[idx]->getValue(offy, myint);
			yval = myint;
		}
		else
			REPORT_ERROR("MetaDataTable::addToCPlot2D ERROR: can only plot y-axis double, int or long int");

		CDataPoint point(xval, yval);
		dataSet.AddDataPoint(point);

	}

	plot2D->AddDataSet(dataSet);

	if (xaxis != EMDL_UNDEFINED)
		plot2D->SetXAxisTitle(EMDL::label2Str(xaxis));
	plot2D->SetYAxisTitle(EMDL::label2Str(yaxis));

}

void MetaDataTable::printLabels(std::ostream &ost)
{
	for (int i = 0; i < activeLabels.size(); i++)
	{
		ost << EMDL::label2Str(activeLabels[i]) << "\n";
	}
}

void MetaDataTable::randomiseOrder()
{
	std::random_device rd;
	std::mt19937 rng(rd());
	std::shuffle(objects.begin(), objects.end(), rng);
}

void MetaDataTable::checkObjectID(long id, std::string caller) const
{
	if (id >= objects.size() || id < 0)
	{
		std::stringstream sts0, sts1;
		sts0 << id;
		sts1 << objects.size();
		REPORT_ERROR(caller+": object " + sts0.str()
					 + " out of bounds! (" + sts1.str() + " objects present)");
	}
}

//FIXME: does not support unknownLabels but this function is only used by relion_star_handler
//       so I will leave this for future...
void compareMetaDataTable(MetaDataTable &MD1, MetaDataTable &MD2,
		MetaDataTable &MDboth, MetaDataTable &MDonly1, MetaDataTable &MDonly2,
		EMDLabel label1, double eps, EMDLabel label2, EMDLabel label3)
{
	if (!MD1.containsLabel(label1))
		REPORT_ERROR("compareMetaDataTableEqualLabel::ERROR MD1 does not contain the specified label1.");
	if (!MD2.containsLabel(label1))
		REPORT_ERROR("compareMetaDataTableEqualLabel::ERROR MD2 does not contain the specified label1.");

	if (label2 != EMDL_UNDEFINED)
	{
		if (!EMDL::isDouble(label1) || !EMDL::isDouble(label2))
			REPORT_ERROR("compareMetaDataTableEqualLabel::ERROR 2D or 3D distances are only allowed for doubles.");
		if (!MD1.containsLabel(label2))
			REPORT_ERROR("compareMetaDataTableEqualLabel::ERROR MD1 does not contain the specified label2.");
		if (!MD2.containsLabel(label2))
			REPORT_ERROR("compareMetaDataTableEqualLabel::ERROR MD2 does not contain the specified label2.");
	}

	if (label3 != EMDL_UNDEFINED)
	{
		if (!EMDL::isDouble(label3))
			REPORT_ERROR("compareMetaDataTableEqualLabel::ERROR 3D distances are only allowed for doubles.");
		if (!MD1.containsLabel(label3))
			REPORT_ERROR("compareMetaDataTableEqualLabel::ERROR MD1 does not contain the specified label3.");
		if (!MD2.containsLabel(label3))
			REPORT_ERROR("compareMetaDataTableEqualLabel::ERROR MD2 does not contain the specified label3.");
	}

	MDboth.clear();
	MDonly1.clear();
	MDonly2.clear();
	MDboth.setName(MD1.getName());
	MDonly1.setName(MD1.getName());
	MDonly2.setName(MD1.getName());

	const long int N1 = static_cast<long int>(MD1.numberOfObjects());
	const long int N2 = static_cast<long int>(MD2.numberOfObjects());

	const bool is_str = EMDL::isString(label1);
	const bool is_int = EMDL::isInt(label1);
	const bool is_dbl = EMDL::isDouble(label1);
	if (N1 > 0 && !is_str && !is_int && !is_dbl)
		REPORT_ERROR("compareMetaDataTableEqualLabel ERROR: only implemented for strings, integers or doubles");

	std::vector<uint8_t> removed2(static_cast<size_t>(N2), 0);

	if (N1 == 0)
	{
		MDonly2.reserve(static_cast<size_t>(N2));
		for (long int j = 0; j < N2; j++)
			MDonly2.addObject(MD2.getObject(j));
		return;
	}
	if (N2 == 0)
	{
		MDonly1.reserve(static_cast<size_t>(N1));
		for (long int i = 0; i < N1; i++)
			MDonly1.addObject(MD1.getObject(i));
		return;
	}

	MDboth.reserve(static_cast<size_t>(std::min(N1, N2)));
	MDonly1.reserve(static_cast<size_t>(N1));

	if (is_str)
	{
		std::unordered_map<std::string, long int> first_idx;
		first_idx.reserve(static_cast<size_t>(N2));
		std::string s;
		for (long int j = 0; j < N2; j++)
		{
			MD2.getValue(label1, s, j);
			// emplace preserves the lowest index j on duplicate keys
			first_idx.emplace(s, j);
		}
		for (long int i = 0; i < N1; i++)
		{
			MD1.getValue(label1, s, i);
			auto it = first_idx.find(s);
			if (it != first_idx.end())
			{
				removed2[static_cast<size_t>(it->second)] = 1;
				MDboth.addObject(MD1.getObject(i));
			}
			else
			{
				MDonly1.addObject(MD1.getObject(i));
			}
		}
	}
	else if (is_int)
	{
		const long int max_diff = ROUND(eps);
		if (max_diff < 0)
		{
			for (long int i = 0; i < N1; i++)
				MDonly1.addObject(MD1.getObject(i));
		}
		else if (max_diff == 0)
		{
			std::unordered_map<long int, long int> first_idx;
			first_idx.reserve(static_cast<size_t>(N2));
			long int v = 0;
			for (long int j = 0; j < N2; j++)
			{
				MD2.getValue(label1, v, j);
				first_idx.emplace(v, j);
			}
			for (long int i = 0; i < N1; i++)
			{
				MD1.getValue(label1, v, i);
				auto it = first_idx.find(v);
				if (it != first_idx.end())
				{
					removed2[static_cast<size_t>(it->second)] = 1;
					MDboth.addObject(MD1.getObject(i));
				}
				else
				{
					MDonly1.addObject(MD1.getObject(i));
				}
			}
		}
		else
		{
			std::vector<std::pair<long int, long int>> arr(static_cast<size_t>(N2));
			for (long int j = 0; j < N2; j++)
			{
				long int v = 0;
				MD2.getValue(label1, v, j);
				arr[static_cast<size_t>(j)] = {v, j};
			}
			std::sort(arr.begin(), arr.end());
			std::vector<long> orig_idx(static_cast<size_t>(N2));
			for (size_t k = 0; k < arr.size(); k++)
				orig_idx[k] = arr[k].second;
			SparseTableMinLong rmq;
			rmq.build(orig_idx);

			for (long int i = 0; i < N1; i++)
			{
				long int v1 = 0;
				MD1.getValue(label1, v1, i);
				const long int lo = (v1 < std::numeric_limits<long int>::min() + max_diff)
				                        ? std::numeric_limits<long int>::min()
				                        : (v1 - max_diff);
				const long int hi = (v1 > std::numeric_limits<long int>::max() - max_diff)
				                        ? std::numeric_limits<long int>::max()
				                        : (v1 + max_diff);
				auto it_l = std::lower_bound(arr.begin(), arr.end(), std::make_pair(lo, std::numeric_limits<long int>::min()));
				auto it_r = std::upper_bound(arr.begin(), arr.end(), std::make_pair(hi, std::numeric_limits<long int>::max()));
				if (it_l < it_r)
				{
					const long match_j = rmq.query(static_cast<size_t>(it_l - arr.begin()),
					                               static_cast<size_t>(it_r - arr.begin()) - 1);
					removed2[static_cast<size_t>(match_j)] = 1;
					MDboth.addObject(MD1.getObject(i));
				}
				else
				{
					MDonly1.addObject(MD1.getObject(i));
				}
			}
		}
	}
	else // is_dbl
	{
		const bool has2 = (label2 != EMDL_UNDEFINED);
		const bool has3 = (label3 != EMDL_UNDEFINED);

		if (eps < 0.0 || std::isnan(eps))
		{
			for (long int i = 0; i < N1; i++)
				MDonly1.addObject(MD1.getObject(i));
		}
		else if (!std::isfinite(eps))
		{
			// eps == +Inf: exact linear scan fallback
			for (long int i = 0; i < N1; i++)
			{
				double x1 = 0.0, y1 = 0.0, z1 = 0.0;
				MD1.getValue(label1, x1, i);
				if (has2) MD1.getValue(label2, y1, i);
				if (has3) MD1.getValue(label3, z1, i);
				long int match_j = -1;
				for (long int j = 0; j < N2; j++)
				{
					double x2 = 0.0, y2 = 0.0, z2 = 0.0;
					MD2.getValue(label1, x2, j);
					if (has2) MD2.getValue(label2, y2, j);
					if (has3) MD2.getValue(label3, z2, j);
					double dist = std::sqrt((x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2) + (z1 - z2) * (z1 - z2));
					if (ABS(dist) <= eps)
					{
						match_j = j;
						break;
					}
				}
				if (match_j >= 0)
				{
					removed2[static_cast<size_t>(match_j)] = 1;
					MDboth.addObject(MD1.getObject(i));
				}
				else
				{
					MDonly1.addObject(MD1.getObject(i));
				}
			}
		}
		else if (eps == 0.0)
		{
			// Exact tuple map normalizing -0.0 -> +0.0, preserving lowest-index first-match
			std::unordered_map<ExactDoubleTupleKey, long int, ExactDoubleTupleHash> first_idx;
			first_idx.reserve(static_cast<size_t>(N2));
			for (long int j = 0; j < N2; j++)
			{
				double x2 = 0.0, y2 = 0.0, z2 = 0.0;
				MD2.getValue(label1, x2, j);
				if (has2) MD2.getValue(label2, y2, j);
				if (has3) MD2.getValue(label3, z2, j);
				if (!std::isfinite(x2) || !std::isfinite(y2) || !std::isfinite(z2))
					continue;
				if (x2 == 0.0) x2 = 0.0;
				if (y2 == 0.0) y2 = 0.0;
				if (z2 == 0.0) z2 = 0.0;
				first_idx.emplace(ExactDoubleTupleKey{x2, y2, z2}, j);
			}
			for (long int i = 0; i < N1; i++)
			{
				double x1 = 0.0, y1 = 0.0, z1 = 0.0;
				MD1.getValue(label1, x1, i);
				if (has2) MD1.getValue(label2, y1, i);
				if (has3) MD1.getValue(label3, z1, i);
				if (!std::isfinite(x1) || !std::isfinite(y1) || !std::isfinite(z1))
				{
					MDonly1.addObject(MD1.getObject(i));
					continue;
				}
				if (x1 == 0.0) x1 = 0.0;
				if (y1 == 0.0) y1 = 0.0;
				if (z1 == 0.0) z1 = 0.0;
				auto it = first_idx.find(ExactDoubleTupleKey{x1, y1, z1});
				if (it != first_idx.end())
				{
					removed2[static_cast<size_t>(it->second)] = 1;
					MDboth.addObject(MD1.getObject(i));
				}
				else
				{
					MDonly1.addObject(MD1.getObject(i));
				}
			}
		}
		else if (!has2 && !has3)
		{
			// 1D eps > 0: sorted range + Sparse-Table RMQ over original indices
			std::vector<std::pair<double, long int>> arr;
			arr.reserve(static_cast<size_t>(N2));
			for (long int j = 0; j < N2; j++)
			{
				double x2 = 0.0;
				MD2.getValue(label1, x2, j);
				if (std::isfinite(x2))
					arr.push_back({x2, j});
			}
			std::sort(arr.begin(), arr.end());
			std::vector<long> orig_idx(arr.size());
			for (size_t k = 0; k < arr.size(); k++)
				orig_idx[k] = arr[k].second;
			SparseTableMinLong rmq;
			rmq.build(orig_idx);

			for (long int i = 0; i < N1; i++)
			{
				double x1 = 0.0;
				MD1.getValue(label1, x1, i);
				if (!std::isfinite(x1) || arr.empty())
				{
					MDonly1.addObject(MD1.getObject(i));
					continue;
				}
				const double lo_wide = std::nextafter(x1 - eps, -std::numeric_limits<double>::infinity());
				const double hi_wide = std::nextafter(x1 + eps,  std::numeric_limits<double>::infinity());
				size_t l = static_cast<size_t>(
					std::lower_bound(arr.begin(), arr.end(), std::make_pair(lo_wide, std::numeric_limits<long int>::min())) - arr.begin());
				size_t r = static_cast<size_t>(
					std::upper_bound(arr.begin(), arr.end(), std::make_pair(hi_wide, std::numeric_limits<long int>::max())) - arr.begin());

				auto matches1d = [&](double x2) -> bool {
					double d = std::sqrt((x1 - x2) * (x1 - x2));
					return (ABS(d) <= eps);
				};
				while (l < r && !matches1d(arr[l].first)) l++;
				while (r > l && !matches1d(arr[r - 1].first)) r--;

				if (l < r)
				{
					const long match_j = rmq.query(l, r - 1);
					removed2[static_cast<size_t>(match_j)] = 1;
					MDboth.addObject(MD1.getObject(i));
				}
				else
				{
					MDonly1.addObject(MD1.getObject(i));
				}
			}
		}
		else
		{
			// 2D / 3D eps > 0: spatial hash storing ascending indices per cell + early break j >= best_idx
			std::vector<double> x2s(static_cast<size_t>(N2), 0.0);
			std::vector<double> y2s(static_cast<size_t>(N2), 0.0);
			std::vector<double> z2s(static_cast<size_t>(N2), 0.0);
			const double cell = eps * (1.0 + 1e-9);
			constexpr double kMaxGridCoord = 1e12;
			auto toCell = [&](double v, int64_t &c) -> bool {
				if (!std::isfinite(v)) return false;
				const double q = std::floor(v / cell);
				if (!std::isfinite(q) || q < -kMaxGridCoord || q > kMaxGridCoord) return false;
				c = static_cast<int64_t>(q);
				return true;
			};

			std::unordered_map<GridCellKey, std::vector<long int>, GridCellKeyHash> grid;
			grid.reserve(static_cast<size_t>(N2));
			std::vector<long int> fallback2;

			for (long int j = 0; j < N2; j++)
			{
				double x2 = 0.0, y2 = 0.0, z2 = 0.0;
				MD2.getValue(label1, x2, j);
				if (has2) MD2.getValue(label2, y2, j);
				if (has3) MD2.getValue(label3, z2, j);
				x2s[static_cast<size_t>(j)] = x2;
				y2s[static_cast<size_t>(j)] = y2;
				z2s[static_cast<size_t>(j)] = z2;

				int64_t cx = 0, cy = 0, cz = 0;
				if (std::isfinite(cell) && cell > 0.0 &&
				    toCell(x2, cx) && (!has2 || toCell(y2, cy)) && (!has3 || toCell(z2, cz)))
				{
					grid[GridCellKey{cx, cy, cz}].push_back(j); // strictly ascending j
				}
				else if (std::isfinite(x2) && std::isfinite(y2) && std::isfinite(z2))
				{
					fallback2.push_back(j);
				}
			}

			const int dy_min = has2 ? -1 : 0, dy_max = has2 ? 1 : 0;
			const int dz_min = has3 ? -1 : 0, dz_max = has3 ? 1 : 0;

			for (long int i = 0; i < N1; i++)
			{
				double x1 = 0.0, y1 = 0.0, z1 = 0.0;
				MD1.getValue(label1, x1, i);
				if (has2) MD1.getValue(label2, y1, i);
				if (has3) MD1.getValue(label3, z1, i);

				if (!std::isfinite(x1) || !std::isfinite(y1) || !std::isfinite(z1))
				{
					MDonly1.addObject(MD1.getObject(i));
					continue;
				}

				long int best_idx = N2;
				int64_t cx = 0, cy = 0, cz = 0;
				if (std::isfinite(cell) && cell > 0.0 &&
				    toCell(x1, cx) && (!has2 || toCell(y1, cy)) && (!has3 || toCell(z1, cz)))
				{
					for (int dx = -1; dx <= 1; dx++)
					for (int dy = dy_min; dy <= dy_max; dy++)
					for (int dz = dz_min; dz <= dz_max; dz++)
					{
						auto it = grid.find(GridCellKey{cx + dx, cy + dy, cz + dz});
						if (it == grid.end()) continue;
						const std::vector<long int> &vec = it->second;
						for (size_t k = 0; k < vec.size(); k++)
						{
							const long int j = vec[k];
							if (j >= best_idx) break;
							const double rx = x1 - x2s[static_cast<size_t>(j)];
							const double ry = y1 - y2s[static_cast<size_t>(j)];
							const double rz = z1 - z2s[static_cast<size_t>(j)];
							const double dist = std::sqrt(rx * rx + ry * ry + rz * rz);
							if (ABS(dist) <= eps)
							{
								best_idx = j;
								break;
							}
						}
					}
					for (size_t k = 0; k < fallback2.size(); k++)
					{
						const long int j = fallback2[k];
						if (j >= best_idx) break;
						const double rx = x1 - x2s[static_cast<size_t>(j)];
						const double ry = y1 - y2s[static_cast<size_t>(j)];
						const double rz = z1 - z2s[static_cast<size_t>(j)];
						const double dist = std::sqrt(rx * rx + ry * ry + rz * rz);
						if (ABS(dist) <= eps)
						{
							best_idx = j;
							break;
						}
					}
				}
				else
				{
					for (long int j = 0; j < N2; j++)
					{
						const double rx = x1 - x2s[static_cast<size_t>(j)];
						const double ry = y1 - y2s[static_cast<size_t>(j)];
						const double rz = z1 - z2s[static_cast<size_t>(j)];
						const double dist = std::sqrt(rx * rx + ry * ry + rz * rz);
						if (ABS(dist) <= eps)
						{
							best_idx = j;
							break;
						}
					}
				}

				if (best_idx < N2)
				{
					removed2[static_cast<size_t>(best_idx)] = 1;
					MDboth.addObject(MD1.getObject(i));
				}
				else
				{
					MDonly1.addObject(MD1.getObject(i));
				}
			}
		}
	}

	MDonly2.reserve(static_cast<size_t>(N2));
	for (long int j = 0; j < N2; j++)
	{
		if (!removed2[static_cast<size_t>(j)])
		{
			MDonly2.addObject(MD2.getObject(j));
		}
	}
}

MetaDataTable MetaDataTable::combineMetaDataTables(std::vector<MetaDataTable> &MDin)
{
	MetaDataTable MDc;

	if (MDin.size() == 0)
	{
		REPORT_ERROR("combineMetaDataTables ERROR: No input STAR files selected!");
	}
	else if (MDin.size() == 1 )
	{
		MDc = MDin[0];
	}
	else
	{
		// Find which taTable combineMetaDataTables
		MetaDataTable commonLabels;

		// Loop over all labels in the first STAR files.
		// activeLabels is private but accessible from other instances of the same class in C++.
		for (size_t i = 0; i < MDin[0].activeLabels.size(); i++)
		{
			// Check their presence in each of the input files
			bool is_present = true;

			EMDLabel thisLabel = MDin[0].activeLabels[i];
			std::string unknownLabel = "";
			if (thisLabel == EMDL_UNKNOWN_LABEL)
				unknownLabel = MDin[0].getUnknownLabelNameAt(i);

			for (size_t j = 1; j < MDin.size(); j++)
			{
				is_present = MDin[j].containsLabel(thisLabel, unknownLabel);

				if (!is_present)
					break;
			}

			if (is_present)
			{
				commonLabels.addLabel(thisLabel, unknownLabel);
			}
		}

		// Disable any labels of any of the input tables that do not occur in all input tables
		for (int i = 0; i < MDin.size(); i++)
		{
			bool changed = true;
			while (changed)
			{
				changed = false;
				for (int j = 0; j < MDin[i].activeLabels.size(); j++)
				{
					EMDLabel thisLabel = MDin[i].activeLabels[j];
					std::string unknownLabel = "";
					if (thisLabel == EMDL_UNKNOWN_LABEL)
						unknownLabel = MDin[i].getUnknownLabelNameAt(j);

					if (!commonLabels.containsLabel(thisLabel, unknownLabel))
					{
						MDin[i].deactivateLabel(thisLabel, unknownLabel);
						std::cerr << " + WARNING: ignoring label " << (unknownLabel == "" ? EMDL::label2Str(thisLabel) : unknownLabel) << " in " << i+1 << "th STAR file because it is not present in all STAR files to be combined." << std::endl;
						changed = true;
						break;
					}
				}
			}
		}

		// Then we can just append entire tables
		size_t total_rows = 0;
		for (size_t j = 0; j < MDin.size(); j++)
			total_rows += MDin[j].numberOfObjects();
		MDc.reserve(total_rows);
		for (size_t j = 0; j < MDin.size(); j++)
		{
			MDc.append(MDin[j]);
		}
	}

	return MDc;
}

bool MetaDataTable::compareLabels(const MetaDataTable &MD1, const MetaDataTable &MD2)
{
	if (MD1.activeLabels.size() != MD2.activeLabels.size())
		return false;

	// Since we have the same number of labels, it suffices to check
	// all labels in MD1 is present in MD2.
	for (size_t id = 0; id < MD1.activeLabels.size(); id++)
	{
		EMDLabel l = MD1.activeLabels[id];
		std::string unknownLabel = "";
		if (l == EMDL_UNKNOWN_LABEL)
			unknownLabel = MD1.getUnknownLabelNameAt(id);

		if (!MD2.containsLabel(l, unknownLabel))
			return false;
	}

	return true;
}

MetaDataTable subsetMetaDataTable(MetaDataTable &MDin, EMDLabel label, RFLOAT min_value, RFLOAT max_value)
{
	if (!(EMDL::isInt(label) || EMDL::isDouble(label)) )
		REPORT_ERROR("subsetMetadataTable ERROR: can only make a subset selection based on numbers");

	if (!MDin.containsLabel(label))
		REPORT_ERROR("subsetMetadataTable ERROR: input MetaDataTable does not contain label: " +  EMDL::label2Str(label));

	MetaDataTable MDout;
	MDout.setName(MDin.getName());
	MDout.reserve(MDin.numberOfObjects());
	FOR_ALL_OBJECTS_IN_METADATA_TABLE(MDin)
	{
		bool do_include = false;
		if (EMDL::isInt(label))
		{
			long val;
			MDin.getValue(label, val);
			do_include = ((RFLOAT)val <= max_value && (RFLOAT)val >= min_value);
		}
		else
		{
			RFLOAT val;
			MDin.getValue(label, val);
			do_include = ((RFLOAT)val <= max_value && (RFLOAT)val >= min_value);
		}

		if (do_include)
		{
			MDout.addObject(MDin.getObject(current_object));
		}

	}

	return MDout;

}

MetaDataTable subsetMetaDataTable(MetaDataTable &MDin, EMDLabel label, std::string search_str, bool exclude)
{

	if (!EMDL::isString(label))
		REPORT_ERROR("subsetMetadataTable ERROR: can only make a subset selection based on strings");

	if (!MDin.containsLabel(label))
		REPORT_ERROR("subsetMetadataTable ERROR: input MetaDataTable does not contain label: " +  EMDL::label2Str(label));

	MetaDataTable MDout;
	MDout.setName(MDin.getName());
	MDout.reserve(MDin.numberOfObjects());
	FOR_ALL_OBJECTS_IN_METADATA_TABLE(MDin)
	{
		std::string val;
		MDin.getValue(label, val);

		bool found = (val.find(search_str) != std::string::npos);

		if ((!exclude && found) || (exclude && !found))
		{
			MDout.addObject(MDin.getObject(current_object));
		}
	}

	return MDout;
}

MetaDataTable removeDuplicatedParticles(MetaDataTable &MDin, EMDLabel mic_label, RFLOAT threshold, RFLOAT origin_scale, FileName fn_removed, bool verb)
{
	// Sanity check
    if (!MDin.containsLabel(EMDL_ORIENT_ORIGIN_X_ANGSTROM) || !MDin.containsLabel(EMDL_ORIENT_ORIGIN_Y_ANGSTROM))
        REPORT_ERROR("You need rlnOriginXAngst and rlnOriginYAngst to remove duplicated particles");

    if (mic_label == EMDL_MICROGRAPH_NAME && !MDin.containsLabel(EMDL_IMAGE_COORD_X) && !MDin.containsLabel(EMDL_IMAGE_COORD_Y))
        REPORT_ERROR("You need rlnCoordinateX, rlnCoordinateY to remove duplicated particles");

    if (mic_label == EMDL_TOMO_NAME && !MDin.containsLabel(EMDL_IMAGE_CENT_COORD_X_ANGST) && !MDin.containsLabel(EMDL_IMAGE_CENT_COORD_Y_ANGST))
        REPORT_ERROR("You need rlnCenteredCoordinateXAngst, rlnCenteredCoordinateYAngst to remove duplicated particles");

	if (!MDin.containsLabel(mic_label))
		REPORT_ERROR("STAR file does not contain " + EMDL::label2Str(mic_label));

	std::vector<bool> valid(MDin.numberOfObjects(), true);
	std::vector<RFLOAT> xs(MDin.numberOfObjects(), 0.0);
	std::vector<RFLOAT> ys(MDin.numberOfObjects(), 0.0);
    std::vector<RFLOAT> zs;

    bool dataIs3D = false;
    if (MDin.containsLabel(EMDL_IMAGE_CENT_COORD_Z_ANGST))
    {
        if (!MDin.containsLabel(EMDL_ORIENT_ORIGIN_Z_ANGSTROM))
            REPORT_ERROR("You need rlnOriginZAngst to remove duplicated 3D particles");
        dataIs3D = true;
        zs.resize(MDin.numberOfObjects(), 0.0);
    }

    RFLOAT threshold_sq = threshold * threshold;

	// group by micrograph
	std::unordered_map<std::string, std::vector<long> > grouped;
	FOR_ALL_OBJECTS_IN_METADATA_TABLE(MDin)
	{
		std::string mic_name;
		MDin.getValue(mic_label, mic_name);

		RFLOAT val1, val2;
        if (mic_label == EMDL_MICROGRAPH_NAME)
        {
		    MDin.getValue(EMDL_ORIENT_ORIGIN_X_ANGSTROM, val1);
            MDin.getValue(EMDL_IMAGE_COORD_X, val2);
            xs[current_object] = -val1 * origin_scale + val2;
            MDin.getValue(EMDL_ORIENT_ORIGIN_Y_ANGSTROM, val1);
            MDin.getValue(EMDL_IMAGE_COORD_Y, val2);
            ys[current_object] = -val1 * origin_scale + val2;
        }
        if (mic_label == EMDL_TOMO_NAME)
        {
		    MDin.getValue(EMDL_ORIENT_ORIGIN_X_ANGSTROM, val1);
            MDin.getValue(EMDL_IMAGE_CENT_COORD_X_ANGST, val2);
            xs[current_object] = -val1 * origin_scale + val2;
            MDin.getValue(EMDL_ORIENT_ORIGIN_Y_ANGSTROM, val1);
            MDin.getValue(EMDL_IMAGE_CENT_COORD_Y_ANGST, val2);
            ys[current_object] = -val1 * origin_scale + val2;
        }
		if (dataIs3D)
        {
            MDin.getValue(EMDL_ORIENT_ORIGIN_Z_ANGSTROM, val1);
            if (mic_label == EMDL_MICROGRAPH_NAME) MDin.getValue(EMDL_IMAGE_COORD_Z, val2);
            if (mic_label == EMDL_TOMO_NAME) MDin.getValue(EMDL_IMAGE_CENT_COORD_Z_ANGST, val2);
            zs[current_object] = -val1 * origin_scale + val2;
        }

		grouped[mic_name].push_back(current_object);
	}

	// find duplicate (100% bit-exact pairwise-independent spatial grid hash)
	if (threshold >= 0.0 && !std::isnan(threshold))
	{
		const double cell = (threshold > 0.0) ? (static_cast<double>(threshold) * (1.0 + 1e-9)) : 1.0;
		const bool use_grid_global = std::isfinite(cell) && cell > 0.0 && std::isfinite(threshold_sq);
		constexpr double kMaxGridCoord = 1e12;
		auto toCell = [&](RFLOAT v, int64_t &c) -> bool {
			const double dv = static_cast<double>(v);
			if (!std::isfinite(dv)) return false;
			const double q = std::floor(dv / cell);
			if (!std::isfinite(q) || q < -kMaxGridCoord || q > kMaxGridCoord) return false;
			c = static_cast<int64_t>(q);
			return true;
		};

		const int dz_min = dataIs3D ? -1 : 0;
		const int dz_max = dataIs3D ? 1 : 0;

		for (auto it = grouped.begin(); it != grouped.end(); ++it)
		{
			const std::vector<long> &ids = it->second;
			const long n_particles = static_cast<long>(ids.size());

			if (!use_grid_global || n_particles <= 32)
			{
				for (long i = 0; i < n_particles; i++)
				{
					const long part_id1 = ids[static_cast<size_t>(i)];
					const RFLOAT x1 = xs[part_id1], y1 = ys[part_id1];
					const RFLOAT z1 = dataIs3D ? zs[part_id1] : RFLOAT(0);
					for (long j = i + 1; j < n_particles; j++)
					{
						const long part_id2 = ids[static_cast<size_t>(j)];
						RFLOAT dist_sq = (x1 - xs[part_id2]) * (x1 - xs[part_id2]) +
						                 (y1 - ys[part_id2]) * (y1 - ys[part_id2]);
						if (dataIs3D)
							dist_sq += (z1 - zs[part_id2]) * (z1 - zs[part_id2]);
						if (dist_sq <= threshold_sq)
						{
							valid[part_id1] = false;
							break;
						}
					}
				}
				continue;
			}

			std::unordered_map<GridCellKey, std::vector<long>, GridCellKeyHash> grid;
			grid.reserve(static_cast<size_t>(n_particles));
			std::vector<long> fallback_local;
			std::vector<GridCellKey> keys(static_cast<size_t>(n_particles));
			std::vector<uint8_t> in_grid(static_cast<size_t>(n_particles), 0);

			for (long i = 0; i < n_particles; i++)
			{
				const long pid = ids[static_cast<size_t>(i)];
				int64_t cx = 0, cy = 0, cz = 0;
				if (toCell(xs[pid], cx) && toCell(ys[pid], cy) && (!dataIs3D || toCell(zs[pid], cz)))
				{
					GridCellKey k{cx, cy, cz};
					keys[static_cast<size_t>(i)] = k;
					in_grid[static_cast<size_t>(i)] = 1;
					grid[k].push_back(i); // strictly ascending local index i
				}
				else
				{
					fallback_local.push_back(i);
				}
			}

			for (long i = 0; i < n_particles; i++)
			{
				const long part_id1 = ids[static_cast<size_t>(i)];
				const RFLOAT x1 = xs[part_id1], y1 = ys[part_id1];
				const RFLOAT z1 = dataIs3D ? zs[part_id1] : RFLOAT(0);

				if (!in_grid[static_cast<size_t>(i)])
				{
					for (long j = i + 1; j < n_particles; j++)
					{
						const long part_id2 = ids[static_cast<size_t>(j)];
						RFLOAT dist_sq = (x1 - xs[part_id2]) * (x1 - xs[part_id2]) +
						                 (y1 - ys[part_id2]) * (y1 - ys[part_id2]);
						if (dataIs3D)
							dist_sq += (z1 - zs[part_id2]) * (z1 - zs[part_id2]);
						if (dist_sq <= threshold_sq)
						{
							valid[part_id1] = false;
							break;
						}
					}
					continue;
				}

				const GridCellKey &kc = keys[static_cast<size_t>(i)];
				bool is_dup = false;
				for (int dx = -1; dx <= 1 && !is_dup; dx++)
				for (int dy = -1; dy <= 1 && !is_dup; dy++)
				for (int dz = dz_min; dz <= dz_max && !is_dup; dz++)
				{
					auto git = grid.find(GridCellKey{kc.x + dx, kc.y + dy, kc.z + dz});
					if (git == grid.end()) continue;
					const std::vector<long> &vec = git->second;
					// Scan backward while local index j > i
					for (size_t k = vec.size(); k-- > 0; )
					{
						const long j = vec[k];
						if (j <= i) break;
						const long part_id2 = ids[static_cast<size_t>(j)];
						RFLOAT dist_sq = (x1 - xs[part_id2]) * (x1 - xs[part_id2]) +
						                 (y1 - ys[part_id2]) * (y1 - ys[part_id2]);
						if (dataIs3D)
							dist_sq += (z1 - zs[part_id2]) * (z1 - zs[part_id2]);
						if (dist_sq <= threshold_sq)
						{
							valid[part_id1] = false;
							is_dup = true;
							break;
						}
					}
				}
				if (!is_dup && !fallback_local.empty())
				{
					for (size_t k = fallback_local.size(); k-- > 0; )
					{
						const long j = fallback_local[k];
						if (j <= i) break;
						const long part_id2 = ids[static_cast<size_t>(j)];
						RFLOAT dist_sq = (x1 - xs[part_id2]) * (x1 - xs[part_id2]) +
						                 (y1 - ys[part_id2]) * (y1 - ys[part_id2]);
						if (dataIs3D)
							dist_sq += (z1 - zs[part_id2]) * (z1 - zs[part_id2]);
						if (dist_sq <= threshold_sq)
						{
							valid[part_id1] = false;
							break;
						}
					}
				}
			}
		}
	}

	MetaDataTable MDout, MDremoved;
    MDout.setName(MDin.getName());
    MDremoved.setName(MDin.getName());
    MDout.reserve(MDin.numberOfObjects());
    long n_removed = 0;
	FOR_ALL_OBJECTS_IN_METADATA_TABLE(MDin)
	{
		if (valid[current_object])
		{
			MDout.addObject(MDin.getObject(current_object));
		}
		else
		{
			MDremoved.addObject(MDin.getObject(current_object));
			n_removed++;
		}
	}

	if (fn_removed != "")
		MDremoved.write(fn_removed);

	std::cout << "Removed " << n_removed << " duplicated objects from " << MDin.numberOfObjects() << " objects." << std::endl;

	return MDout;
}

void writeMultipleTablesToStar(std::vector<MetaDataTable> &MDins, FileName fn_out)
{
    constexpr size_t kMinBuf = 64ULL << 10; // 64 KiB
    constexpr size_t kMaxBuf = 4ULL << 20;  // 4 MiB
    size_t est_bytes = 0;
    for (size_t i = 0; i < MDins.size(); i++)
    {
        const size_t n_obj = MDins[i].numberOfObjects();
        const size_t n_lbl = MDins[i].getActiveLabels().size();
        if (n_obj > 0 && n_lbl > 0)
        {
            if (n_obj > kMaxBuf / 16ULL / n_lbl)
            {
                est_bytes = kMaxBuf;
                break;
            }
            est_bytes += n_obj * n_lbl * 16ULL + 4096ULL;
            if (est_bytes >= kMaxBuf)
            {
                est_bytes = kMaxBuf;
                break;
            }
        }
    }
    const size_t buf_sz = std::max(kMinBuf, std::min(kMaxBuf, est_bytes));
    std::unique_ptr<char[]> io_buf(new char[buf_sz]);

    // Write to collision-free temporary file first (safe under concurrent multi-node MPI writes)
    FileName fn_tmp = neon_env::uniqueTmpPath(fn_out);

    std::ofstream fh;
    fh.rdbuf()->pubsetbuf(io_buf.get(), static_cast<std::streamsize>(buf_sz));
    fh.open((fn_tmp).c_str(), std::ios::out);
    if (!fh)
        REPORT_ERROR( (std::string)"MetaDataTable::write: cannot write to file: " + fn_tmp);

    // Write all the tables
    for (int i = 0; i < MDins.size(); i++)
    {
        MDins[i].write(fh);
    }

    fh.flush();
    fh.close();
    if (!fh)
    {
        const int err = errno;
        std::remove(fn_tmp.c_str());
        REPORT_ERROR((std::string)"writeMultipleTablesToStar: failed writing file: " + fn_out + " (" + std::strerror(err) + ")");
    }

    // Rename to prevent errors with programs in pipeliner reading in incomplete STAR files
    if (std::rename(fn_tmp.c_str(), fn_out.c_str()) != 0)
    {
        const int err = errno;
        std::remove(fn_tmp.c_str());
        REPORT_ERROR((std::string)"writeMultipleTablesToStar: failed renaming " + fn_tmp + " to " + fn_out + " (" + std::strerror(err) + ")");
    }
}

