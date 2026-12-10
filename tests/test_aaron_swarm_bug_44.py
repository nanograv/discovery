"""CW ExtSignal Fourier error at the TOAs on the projection-window edge.

The monochromatic projection is periodic on its basis interval. When that
interval is exactly ``[mintoa, mintoa + T]``, the truncated series at each
pulsar's first and last TOA tends to the average of the two endpoint values
and does not improve as more components are added.
"""

import numpy as np
import jax.numpy as jnp

import discovery as ds


def _pulsar():
    """24 TOAs over 10 years, with the first and last exactly on the span ends."""
    span = 10.0 * 365.25 * 86400.0
    rng = np.random.default_rng(1)
    interior = np.sort(rng.uniform(span / 24.0, span * (1.0 - 1.0 / 24.0), 22))
    toas = np.sort(np.concatenate([[0.0], interior, [span]]))
    psr = ds.Pulsar()
    psr.name = "J0000+0000"
    psr.toas = toas
    psr.mintoa = float(toas.min())
    psr.maxtoa = float(toas.max())
    psr.pos = np.array([0.2, 0.4, np.sqrt(1.0 - 0.04 - 0.16)])
    return psr, span


# A few cycles across the span, so the signal does not match at the two ends.
_CW = dict(log10_h0=-14.0, log10_f0=-8.0, ra=1.0, sindec=0.2, cosinc=0.1,
           psi=0.3, phi_earth=1.3, phi_psr=2.1)


def _edge_errors(psr, span, components):
    ext = ds.makecw_extsignal([psr], components=components, T=span, pulsarterm=True, name="cw")
    params = {f"cw_{k}": v for k, v in _CW.items() if k != "phi_psr"}
    params[f"{psr.name}_cw_phi_psr"] = _CW["phi_psr"]
    rec = np.asarray(ext.Fs[0]) @ np.asarray(ext.coeffs(params))[0]
    delay = ds.makedelay_binary(pulsarterm=True)
    truth = np.asarray(delay(
        jnp.asarray(psr.toas), jnp.asarray(psr.pos),
        *[_CW[k] for k in ("log10_h0", "log10_f0", "ra", "sindec", "cosinc",
                           "psi", "phi_earth", "phi_psr")],
    ))
    diff = rec - truth
    scale = np.std(truth)
    mid = (psr.toas > 0.15 * span) & (psr.toas < 0.85 * span)
    # Remove the interior mean so a missing DC term is not counted as edge Gibbs error.
    demeaned = np.abs(diff - np.mean(diff[mid])) / scale
    return np.std(diff) / scale, demeaned[0], demeaned[-1]


def test_cw_extsignal_edge_error_shrinks_with_components():
    psr, span = _pulsar()
    assert len(psr.toas) <= 32
    low = _edge_errors(psr, span, 16)
    high = _edge_errors(psr, span, 64)
    # Whole-span rms and both endpoint TOAs, which sit on the window boundary.
    for lo, hi in zip(low, high):
        assert hi < 0.5 * lo
