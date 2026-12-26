#ifndef TOMO_CTF_PROGRAM_H
#define TOMO_CTF_PROGRAM_H

#include <string>
#include <vector>
#include <src/jaz/gravis/t4Matrix.h>
#include <src/jaz/gravis/t2Vector.h>

class TomoCtfProgram
{
	public:
		
		TomoCtfProgram() : n_threads(1), thickness(-1), pixSize(1.0), voltage(300.0), Cs(2.7) {}
		
			int n_threads;	
			int thickness;	
			double pixSize, voltage, Cs;
			
			std::string stackFn, projFn, outFn;
				
		void run();		
};

#endif
