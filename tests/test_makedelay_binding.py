import types

import numpy as np

import discovery as ds


def _sin_delay(toas, amp, phi):
    return amp * np.sin(toas + phi)


def test_makedelay_non_leading_pulsar_attribute_name_is_free():
    # 'phi' is a Pulsar attribute, but it follows the free parameter 'amp',
    # so it must stay a free parameter rather than being bound to psr.phi.
    psr = types.SimpleNamespace(name='J0000+0000', toas=np.arange(3.0), phi=0.5)
    delay = ds.makedelay(psr, _sin_delay, name='sin')
    assert 'J0000+0000_sin_phi' in delay.params, (
        f"phi must be a free parameter, got params {delay.params}")
    assert 'J0000+0000_sin_amp' in delay.params, (
        f"amp must be a free parameter, got params {delay.params}")
