#!/bin/tcsh
#$ -pe XXXqueueXXX XXXnodesXXX
#$ -l dedicated=XXXdedicatedXXX 
#$ -e XXXerrfileXXX
#$ -o XXXoutfileXXX
#$ -A Relion 
#$ -cwd
#$ -S /bin/tcsh

set mpi_cmd = ""
if ( XXXmpinodesXXX > 1 ) then
  set mpi_cmd = "mpiexec -mca orte_forward_job_control 1 -n XXXmpinodesXXX"
endif
$mpi_cmd XXXcommandXXX
