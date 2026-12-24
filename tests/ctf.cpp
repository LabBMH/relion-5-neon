#include <catch2/catch.hpp>
#include "src/ctf.h"

//Actually test the getCTF function. You may wish to test the CTF constructor and setters/getters separately.
TEST_CASE( "Test getCTF", "[ctf]" ) {
  CTF ctf;
  ctf.setValues(10000.0, 12000.0, 90.0, 300.0, 2.7, 0.1, 0.0, 1.0, 0.0);
  // Realistic cryo-EM spatial frequency (1/7.07 A^-1): well-conditioned in both FP64 and FP32 CPU builds (P7-01)
  const double val_phys = (double)ctf.getCTF(0.1, 0.1);
  // Analytic CTF at u=(0.1, 0.1), u2=0.02, defocus=11000 A, kV=300, Cs=2.7 mm, Q0=0.1
  REQUIRE(val_phys == Approx(0.8475987).margin(1e-4));
#ifndef RELION_SINGLE_PRECISION
  float val = ctf.getCTF(10.0, 10.0);
  REQUIRE(val == Approx(0.59154));
#endif
}
