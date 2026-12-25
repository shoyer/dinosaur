import sys; from dinosaur import semi_lagrangian_pallas as sp; import pytest
sp._COMPACT=sp._ADJOINT_COMPACT=True
sys.exit(pytest.main(['-q','-p','no:cacheprovider','dinosaur/semi_lagrangian_pallas_test.py',*sys.argv[1:]]))
