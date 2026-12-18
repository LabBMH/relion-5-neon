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
 * Authors:    J.M. De la Rosa Trevin (jmdelarosa@cnb.csic.es)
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
#include "src/metadata_label.h"

//This is needed for static memory allocation
std::map<EMDLabel, EMDLabelData> EMDL::data;
std::map<std::string, EMDLabel> EMDL::names;
std::map<std::string, std::string> EMDL::definitions;
EMDLabelType EMDL::type_table[EMDL_LAST_LABEL];
bool EMDL::has_type[EMDL_LAST_LABEL] = {};
std::string EMDL::str_table[EMDL_LAST_LABEL];
StaticInitialization EMDL::initialization; //Just for initialization

void EMDL::addLabel(EMDLabel label, EMDLabelType type, std::string name, std::string definition)
{
    data[label] = EMDLabelData(type, name);
    if (label >= 0 && label < EMDL_LAST_LABEL)
    {
        type_table[label] = type;
        has_type[label] = true;
        str_table[label] = name;
    }
    names[name] = label;
    definitions[name] = definition;
}

void EMDL::addAltLabel(EMDLabel label, std::string name)
{
    names[name] = label;
}

void EMDL::printDefinitions(std::ostream& out)
{
	out << "+++ RELION MetaDataLabel (EMDL) definitions: +++" << std::endl;
	std::map<std::string, std::string>::const_iterator strIt;

	for (strIt = definitions.begin(); strIt != definitions.end(); strIt++)
	{
		out << std::setw(30) <<strIt->first;

		if (EMDL::isInt(names[strIt->first]))
		{
			out << " (int)    ";
		}
		else if (EMDL::isBool(names[strIt->first]))
		{
			out << " (bool)   ";
		}
		else if (EMDL::isDouble(names[strIt->first]))
		{
			out << " (double) ";
		}
		else if (EMDL::isString(names[strIt->first]))
		{
			out << " (string) ";
		}
        else if (EMDL::isIntVector(names[strIt->first]))
        {
            out << " (vector<int>) ";
        }
		else if (EMDL::isDoubleVector(names[strIt->first]))
		{
			out << " (vector<double>) ";
		}
		else if (EMDL::isUnknown(names[strIt->first]))
		{
			out << " (string) ";
		}
		else
		{
			REPORT_ERROR("EMDL::printDefinitions: unrecognised type");
		}

		out << ": " << strIt->second <<std::endl;
	}
}


EMDLabel  EMDL::str2Label(const std::string &labelName)
{
	std::map<std::string, EMDLabel>::const_iterator it = names.find(labelName);
	if (it == names.end())
		return EMDL_UNDEFINED;
	return it->second;
}//close function str2Label

std::string  EMDL::label2Str(const EMDLabel &label)
{
	if (label < 0 || label >= EMDL_LAST_LABEL || !has_type[label])
		return "";
	return str_table[label];
}//close function label2Str

bool EMDL::isValidLabel(const EMDLabel &label)
{
    return (label > EMDL_UNDEFINED && label < EMDL_LAST_LABEL);
}
bool EMDL::isValidLabel(const std::string &labelName)
{
    EMDLabel label = EMDL::str2Label(labelName);
    return EMDL::isValidLabel(label);
}

