import pytest


def test_import():
    with pytest.raises(AttributeError):
        import meer21cm

        meer21cm.non_existent_module


def test_dir():
    import meer21cm

    assert "MockSimulation" in dir(meer21cm)


def test_dir_los():
    import meer21cm
    import meer21cm.los
    import meer21cm.los_model
    import meer21cm.stack

    assert "LineOfSightPowerSpectrum" in dir(meer21cm)
    assert "RadialTransferFunction" in dir(meer21cm)
    assert "TransverseProjectionModel" in dir(meer21cm)
    assert "CompiledStackingModel" in dir(meer21cm)
    assert "OneDimPowerModel" not in dir(meer21cm)
    assert meer21cm.LineOfSightPowerSpectrum is meer21cm.los.LineOfSightPowerSpectrum
    assert (
        meer21cm.TransverseProjectionModel
        is meer21cm.los_model.TransverseProjectionModel
    )
    assert meer21cm.CompiledStackingModel is meer21cm.stack.CompiledStackingModel


def test_dir_compiled():
    import meer21cm
    import meer21cm.compiled

    assert "CompiledPowerSpectrumModel" in dir(meer21cm)
    assert "CompiledMultipoleModel" in dir(meer21cm)
    assert (
        meer21cm.CompiledPowerSpectrumModel
        is meer21cm.compiled.CompiledPowerSpectrumModel
    )
    assert meer21cm.CompiledMultipoleModel is meer21cm.compiled.CompiledMultipoleModel
