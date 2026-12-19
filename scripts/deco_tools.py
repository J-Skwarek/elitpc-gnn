"""
Shared tools for AGET signal deconvolution studies on ELITPC data.

All functions work on numpy arrays shaped like PEventTPC::myChargeArray:
    (..., 3 directions U/V/W, 3 sections, 256 strips, 512 time cells)
or on plain traces (..., 512).
"""
import numpy as np
from scipy.fft import rfft, irfft, rfftfreq, fft, ifft, fftfreq
from scipy.ndimage import binary_dilation

N_CELLS = 512
N_PAD = 1024          # zero-padding length used to avoid FFT wrap-around


# --------------------------------------------------------------------------
# Data access
# --------------------------------------------------------------------------
def load_events(path, start=0, stop=60):
    """Read the charge images of entries [start, stop) with uproot."""
    import uproot
    tree = uproot.open(path)["TPCData"]
    arr = tree["Event/myChargeArray[3][3][256][512]"].array(
        library="np", entry_start=start, entry_stop=stop)
    return arr.astype(np.float64)


# --------------------------------------------------------------------------
# Electronics response
# --------------------------------------------------------------------------
def aget_response(tau_ns, dt_ns=40.0, n=N_PAD, t0_ns=0.0):
    """
    AGET response h(t) = exp(-3x) x^3 sin(x), x = (t-t0)/tau, clipped at x>pi
    (same parameterisation as StripResponseCalculator, Giovinazzo et al. NIM A 840 (2016) 15).
    Normalised to unit sum -> deconvolution conserves charge (DC gain = 1).
    NOTE: this function peaks at t = 1.166*tau, i.e. tau is NOT the 0->peak time.
    """
    t = np.arange(n) * dt_ns - t0_ns
    x = np.clip(t / tau_ns, 0, None)
    h = np.exp(-3 * x) * x**3 * np.sin(x)
    h[x > np.pi] = 0.0
    return h / h.sum()


def response_from_table(h_table, n=N_PAD):
    """Use a measured response (e.g. from pulser data), sampled at the data's dt, padded to n."""
    h = np.zeros(n)
    h[:len(h_table)] = h_table
    return h / h.sum()


# --------------------------------------------------------------------------
# Deconvolution methods
# --------------------------------------------------------------------------
def notebook_method(ev, tau_ns=232.0, f_cut=2.5e6, order=4, dt=40e-9,
                    active_thr=30.0, write_thr=5.0):
    """
    Re-implementation of the method in Dekonwolucja_danych.ipynb, INCLUDING the
    post-processing that is written to the output file:
      baseline from cells 0-29, only strips with max>30 processed, Butterworth filter,
      no padding, only values > 5 kept.
    """
    x = ev - ev[..., :30].mean(-1, keepdims=True)
    h = aget_response(tau_ns, dt * 1e9, N_CELLS)
    H = fft(h)
    H = np.where(np.abs(H) < 1e-10, 1e-10, H)
    phi = 1.0 / (1.0 + (np.abs(fftfreq(N_CELLS, dt)) / f_cut) ** (2 * order))
    act = x.max(-1) > active_thr
    out = np.zeros_like(x)
    if act.any():
        out[act] = np.real(ifft(fft(x[act], axis=-1) / H * phi, axis=-1))
    return np.where(out > write_thr, out, 0.0)


def target_shape(kind, width, n=N_PAD, centre=0.0, order=4, dt_ns=40.0):
    """
    Desired output pulse shape g(t) for a point charge arriving at t=centre [cells].
      kind='gauss'       : Gaussian, width = sigma [ns]          (no negative lobes)
      kind='butterworth' : |B(f)| = 1/(1+(f/fc)^(2 order)), width = fc [Hz] (rings)
    Returned in the frequency domain (rfft of g), with unit DC gain.
    """
    f = rfftfreq(n, dt_ns * 1e-9)
    if kind == "gauss":
        sig_s = width * 1e-9
        G = np.exp(-0.5 * (2 * np.pi * f * sig_s) ** 2)
    elif kind == "butterworth":
        G = 1.0 / (1.0 + (f / width) ** (2 * order))
    else:
        raise ValueError(kind)
    # shift so that the pulse is centred at `centre` cells (0 = true arrival time)
    return G * np.exp(-2j * np.pi * f * centre * dt_ns * 1e-9)


def make_kernel(h, G, eps=1e-3):
    """Regularised (Tikhonov) inverse: K = G * conj(H) / (|H|^2 + eps)."""
    H = rfft(h)
    return G * np.conj(H) / (np.abs(H) ** 2 + eps)


def deconvolve(ev, K, n_pad=N_PAD):
    """Linear deconvolution of every strip, zero-padded to n_pad. Keeps negative values."""
    shape = ev.shape[:-1] + (n_pad,)
    x = np.zeros(shape)
    x[..., :ev.shape[-1]] = ev
    return irfft(rfft(x, axis=-1) * K, n=n_pad, axis=-1)[..., :ev.shape[-1]]


def kernel_time_response(K, n_pad=N_PAD):
    """Impulse response of the whole deconvolution chain (useful to make a short FIR for C++)."""
    return irfft(K, n=n_pad)


# --------------------------------------------------------------------------
# Diagnostics
# --------------------------------------------------------------------------
def fwhm_cells(y):
    """FWHM in cells with linear interpolation (single-peaked y)."""
    y = np.asarray(y, float)
    i = int(np.argmax(y)); m = y[i] / 2
    l = i
    while l > 0 and y[l] > m:
        l -= 1
    r = i
    while r < len(y) - 1 and y[r] > m:
        r += 1
    lx = l + (m - y[l]) / (y[l + 1] - y[l])
    rx = r - 1 + (m - y[r - 1]) / (y[r] - y[r - 1])
    return rx - lx


def output_pulse(h, K, n_pad=N_PAD, pos=100):
    """What a point charge at cell `pos` looks like after electronics + deconvolution."""
    d = np.zeros(n_pad); d[pos] = 1.0
    raw = irfft(rfft(d) * rfft(h), n=n_pad)
    return raw, irfft(rfft(raw) * K, n=n_pad)


def ringing(y):
    """Negative area / positive area of a pulse (0 = no ringing)."""
    return -y[y < 0].sum() / y[y > 0].sum()


def noise_gain(K):
    """White-noise RMS gain of the filter (output RMS / input RMS)."""
    n = 2 * (len(K) - 1)
    w = np.full(len(K), 2.0); w[0] = 1; w[-1] = 1
    return np.sqrt(np.sum(w * np.abs(K) ** 2) / n)


def cluster_mask(img, seed=35.0, d_strips=2, d_cells=5):
    """TPCReco-like hit clustering: seed hits above threshold, envelope +-d_strips, +-d_cells."""
    m = img > seed
    st = [1] * img.ndim
    st[-2] = 2 * d_strips + 1
    m = binary_dilation(m, structure=np.ones(st, bool))
    st = [1] * img.ndim
    st[-1] = 2 * d_cells + 1
    return binary_dilation(m, structure=np.ones(st, bool))


def charge_per_projection(img, mask):
    """Summed charge in U, V, W (img and mask shaped (3,3,256,512))."""
    return np.array([img[d][mask[d]].sum() for d in range(3)])


# --------------------------------------------------------------------------
# Non-linear, positivity-constrained deconvolution
# --------------------------------------------------------------------------
def richardson_lucy(traces, h, n_iter=50, offset=None, noise_rms=6.9, smooth_cells=0.0, n_pad=N_PAD):
    """
    Richardson-Lucy deconvolution along time (last axis), vectorised over traces.
    Model: data = h (*) x + b,  x >= 0.  b = offset (default 3 x noise RMS) keeps the data positive,
    so noise is not rectified. Output x is the charge arriving at the TRUE time (no AGET delay).
    Conserves charge (sum of x = sum of data - b*N) up to edge effects.
    Same algorithm as ROOT's TSpectrum::DeconvolutionRL (C++ ready-made).
    smooth_cells > 0 applies a final Gaussian smoothing (sigma in cells) to suppress RL 'speckle'.
    """
    b = 3.0 * noise_rms if offset is None else offset
    n = traces.shape[-1]
    y = np.zeros(traces.shape[:-1] + (n_pad,)); y[..., :n] = traces
    y = np.clip(y + b, 1e-3, None)
    Hf = rfft(h, n=n_pad)
    x = np.full_like(y, max(y[..., :n].mean() - b, 1.0))
    x[..., n:] = 0.0
    for _ in range(n_iter):
        m = irfft(rfft(x, axis=-1) * Hf, n=n_pad, axis=-1) + b
        r = y / np.clip(m, 1e-6, None)
        r[..., n:] = 1.0
        x *= irfft(rfft(r, axis=-1) * np.conj(Hf), n=n_pad, axis=-1)
        x[..., n:] = 0.0
        x = np.clip(x, 0, None)
    if smooth_cells > 0:
        f = rfftfreq(n_pad, 1.0)
        x = irfft(rfft(x, axis=-1) * np.exp(-0.5 * (2 * np.pi * f * smooth_cells) ** 2), n=n_pad, axis=-1)
    return x[..., :n]
