# Vectors of the signatures of the releases

Only data, no code.

- `slh_dsa_sha2_128s_sigVer.json`, `slh_dsa_sha2_128s_sigGen.json` – official vectors of NIST ACVP for SLH-DSA (FIPS 205),
  a small choice of the cases of SLH-DSA-SHA2-128s in the pure mode, the values unchanged. Source: National Institute of
  Standards and Technology (NIST), <https://github.com/usnistgov/ACVP-Server>, commit
  `3adf0837732eab0f801b387692b2db2166687208`, folder `gen-val/json-files`. NIST-developed software is expressly provided
  "AS IS"; works of NIST employees are not subject to copyright protection in the United States.
- `orchidea.json`, `openssl.json` – the two signatures in the form shared by the projects of the owner of IRIS, made with
  public test keys by the code of the project ORCHIDEA and by OpenSSL 3.6.5 (from <https://github.com/tarzanislav/orchidea>,
  `kryptografia/tests/dvojpodpis`). The test keys must never be keys of a release; a test watches over it.
