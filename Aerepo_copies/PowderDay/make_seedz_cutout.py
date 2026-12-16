#!/usr/bin/env python
"""Write a single-file Arepo/GFM-style cutout of a SEEDZ snapshot for Powderday's unmodified arepo2pd.py.

Reads the snapshot, sink_snap_* dumps and (for MBH Mdot) sink_particle.pkl read-only. Writes only --out.
  P0: gas + GFM_Metallicity = SneTracerField/Masses (tracer is a conserved metal mass), StarFormationRate = 0
  P4: snapshot P4 + P5 PopII sinks (type 2), with GFM_StellarFormationTime (scale factor), GFM_Metallicity=Zinit*0.02
  P5: MBHs (type 3) with BH_Mass and BH_Mdot (code_mass/code_time, as arepo2pd.py assumes)
The gas, star and BH selection is exactly the +-half kpc cube, because arepo2pd's _bhluminosity uses
all_data() while the region is cut: keep zoom_box_len == --half.
"""
import argparse, os, pickle, sys
import h5py, numpy as np

RUN = '/data/daxal/ProductionRuns/Renaissance/Normal1/0.5Mpc/NoFeedback/'
PKL = '/home/jregan/data/Laureate/ProductionsRuns/Catalogues/HighRes/SmallBoxes/Normal1/NoFeedback/sink_particle.pkl'
CEN = [20735.86484751, 20423.90993456, 19279.88998911]
HERE = os.path.dirname(os.path.abspath(__file__))
SINK = np.dtype({'names': ['mass', 'tform', 'id', 'type', 'Z', 'smass', 'mmass'],
                 'formats': ['f8', 'f8', 'i8', 'i4', 'f8', 'f8', 'f8'],
                 'offsets': [72, 96, 104, 124, 144, 152, 160], 'itemsize': 3400})
ZSUN = 0.02  # sink Zinit is in units of this


def read_sinks(n):
    p = RUN + 'sink_snap_%03d' % n
    with open(p, 'rb') as f:
        t = np.frombuffer(f.read(8), 'f8')[0]
        k = int(np.frombuffer(f.read(4), 'i4')[0])
    assert os.path.getsize(p) == 12 + 3400 * k, p
    if not k:
        return t, np.empty(0, SINK)
    return t, np.array(np.memmap(p, dtype='u1', mode='r', offset=12, shape=(3400 * k,)).view(SINK))


def age_myr(a, h, om, ol):
    """Flat LCDM age at scale factor a."""
    H0 = h * 100 / 3.0856775814913673e19 * 3.15576e13  # 1/Myr
    return 2 / (3 * H0 * np.sqrt(ol)) * np.arcsinh(np.sqrt(ol / om) * np.asarray(a) ** 1.5)


def main():
    global RUN, PKL, CEN
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default=RUN, help='simulation directory containing snapshots and sink_snap files')
    ap.add_argument('--pkl', default=PKL, help='path to sink_particle.pkl')
    centre = ap.add_mutually_exclusive_group()
    centre.add_argument('--center', type=float, nargs=3, default=CEN, metavar=('X', 'Y', 'Z'),
                    help='black-hole position in simulation code coordinates')
    centre.add_argument('--find-center', action='store_true',
                        help='find --bh-id in the snapshot and use its position as the centre')
    ap.add_argument('--snap', type=int, default=156)
    ap.add_argument('--half', type=float, default=5.0, help='box half-width, physical kpc')
    ap.add_argument('--window', type=float, default=1.0, help='Mdot window, Myr')
    ap.add_argument('--bh-id', type=int, default=397342656, help='centre MBH, written first')
    ap.add_argument('--only-bh', action='store_true', help='keep only --bh-id in PartType5')
    ap.add_argument('--out')
    o = ap.parse_args()
    RUN = os.path.join(o.run, '')
    PKL = o.pkl
    CEN = o.center
    out = o.out or os.path.join(HERE, 'cutouts', 'seedz_%03d_%gkpc.hdf5' % (o.snap, o.half))
    if os.path.commonpath((os.path.realpath(out), os.path.realpath(RUN))) == os.path.realpath(RUN):
        sys.exit('refusing to write inside the run directory')
    if os.path.exists(out):
        sys.exit('exists, not overwriting: ' + out)
    os.makedirs(os.path.dirname(out), exist_ok=True)

    base = RUN + 'snapdir_%03d/snap_%03d.' % (o.snap, o.snap)
    with h5py.File(base + '0.hdf5', 'r') as f:
        attrs = {g: dict(f[g].attrs) for g in ('Header', 'Parameters', 'Config') if g in f}
        hdr = attrs['Header']
        dsattrs = {k: dict(v.attrs) for k, v in f['PartType0'].items()}
        nfile = int(hdr['NumFilesPerSnapshot'])
    if o.find_center:
        matches = []
        for i in range(nfile):
            with h5py.File(base + '%d.hdf5' % i, 'r') as f:
                if 'PartType5' in f:
                    indices = np.flatnonzero(f['PartType5/ParticleIDs'][:] == o.bh_id)
                    matches.extend(f['PartType5/Coordinates'][index] for index in indices)
        if len(matches) != 1:
            sys.exit('expected exactly one PartType5 particle with BH ID %s, found %s' % (o.bh_id, len(matches)))
        CEN = matches[0]
        print('BH centre in code coordinates:', CEN)
    pa = attrs.get('Parameters', {})
    h = float(pa.get('HubbleParam', hdr.get('HubbleParam')))
    om = float(pa.get('Omega0', hdr.get('Omega0')))
    ol = float(pa.get('OmegaLambda', hdr.get('OmegaLambda')))
    a = float(hdr['Time'])
    L = o.half * h / a
    print('h Om OL a', h, om, ol, a, ' half-width code', L, ' files', nfile)

    keep = {'PartType0': ['Coordinates', 'Masses', 'Density', 'InternalEnergy', 'ParticleIDs', 'Velocities',
                          'SneTracerField', 'ChemicalAbundances'],
            'PartType4': ['Coordinates', 'Masses', 'Velocities', 'ParticleIDs'],
            'PartType5': ['Coordinates', 'Masses', 'Velocities', 'ParticleIDs']}
    d = {t: {k: [] for k in ks} for t, ks in keep.items()}
    for i in range(nfile):
        with h5py.File(base + '%d.hdf5' % i, 'r') as f:
            for t, ks in keep.items():
                if t not in f:
                    continue
                x = f[t]['Coordinates'][:]
                m = (np.abs(x - CEN) < L).all(1)
                for k in ks:
                    v = x if k == 'Coordinates' else f[t][k][:]
                    v = v[m]
                    d[t][k].append(v.astype('f4') if v.dtype == 'f2' else v)
    d = {t: {k: np.concatenate(v) for k, v in ks.items()} for t, ks in d.items()}
    g, s4, s5 = d['PartType0'], d['PartType4'], d['PartType5']

    # gas
    g['GFM_Metallicity'] = g['SneTracerField'] / g['Masses']
    assert np.isfinite(g['GFM_Metallicity']).all() and (g['GFM_Metallicity'] >= 0).all() and (g['GFM_Metallicity'] < 1).all()
    g['StarFormationRate'] = np.zeros(len(g['Masses']))

    # current sinks: match P5 exactly
    t156, sk = read_sinks(o.snap)
    sk = sk[np.argsort(sk['id'])]
    j = np.searchsorted(sk['id'], s5['ParticleIDs'].astype('i8'))
    if np.any(j >= len(sk)) or not (sk['id'][j] == s5['ParticleIDs'].astype('i8')).all():
        sys.exit('some PartType5 particle IDs are missing from the current sink snapshot')
    S = sk[j]
    print('P5 in box by type', dict(zip(*np.unique(S['type'], return_counts=True))))

    # P4: formation time and Zinit from the latest sink_snap holding each ID
    want = s4['ParticleIDs'].astype('i8')
    o4 = np.argsort(want); ws = want[o4]
    tf, z = np.full(len(ws), np.nan), np.full(len(ws), np.nan)
    for n in range(o.snap - 1, -1, -1):
        if not np.isnan(tf).any():
            break
        if not os.path.exists(RUN + 'sink_snap_%03d' % n):
            continue
        _, r = read_sinks(n)
        r = r[np.isin(r['id'], ws[np.isnan(tf)])]
        k = np.searchsorted(ws, r['id'])
        tf[k], z[k] = r['tform'], r['Z']
        assert (r['type'] == 2).all()
    assert not np.isnan(tf).any(), 'P4 without sink record'
    inv = np.empty_like(o4); inv[o4] = np.arange(len(o4))
    s4['GFM_StellarFormationTime'], s4['GFM_Metallicity'] = tf[inv], z[inv] * ZSUN

    p2 = S['type'] == 2
    stars = {k: np.concatenate([s4[k], s5[k][p2]]) for k in keep['PartType4']}
    stars['GFM_StellarFormationTime'] = np.concatenate([s4['GFM_StellarFormationTime'], S['tform'][p2]])
    stars['GFM_Metallicity'] = np.concatenate([s4['GFM_Metallicity'], S['Z'][p2] * ZSUN])
    stars['FromPartType5'] = np.concatenate([np.zeros(len(want), 'i4'), np.ones(p2.sum(), 'i4')])
    assert (stars['GFM_StellarFormationTime'] > 0).all() and (stars['GFM_StellarFormationTime'] <= a * (1 + 1e-6)).all()

    # MBHs: accreted mass = StellarMass - MergerMass, rate over the last --window Myr as a type 3 sink
    b = np.where(S['type'] == 3)[0]
    with open(PKL, 'rb') as f:
        pk = pickle.load(f)['data']
    now = age_myr(t156, h, om, ol)
    mdot, span = np.zeros(len(b)), np.zeros(len(b))   # Msun/yr, Myr
    for n, q in enumerate(b):
        rec = pk.get(int(S['id'][q]))
        if rec is None:
            continue
        e = [v for t, v in sorted(rec['evolution'].items()) if v['Type'] == 3 and t < t156]
        if not e:
            continue
        tt = np.array([age_myr(v['Time'], h, om, ol) for v in e])
        acc = np.array([v['StellarMass'] - v['MergerMass'] for v in e])
        target = max(now - o.window, tt[0])
        dm = (S['smass'][q] - S['mmass'][q]) - np.interp(target, tt, acc)
        span[n] = now - target
        if span[n] > 0:
            mdot[n] = dm * 1e10 / h / (span[n] * 1e6)
    print('MBH in box', len(b), ' Mdot>0:', (mdot > 0).sum(), ' <0:', (mdot < 0).sum(), ' ==0:', (mdot == 0).sum())
    sel = np.where(mdot > 0)[0]
    if o.only_bh:
        sel = sel[S['id'][b[sel]] == o.bh_id]
    sel = sel[np.argsort(-mdot[sel])]
    sel = sel[np.argsort(S['id'][b[sel]] != o.bh_id, kind='stable')]   # centre MBH first
    if not len(sel) or S['id'][b[sel[0]]] != o.bh_id:
        sys.exit('selected BH %s has no positive accretion rate in the sink history' % o.bh_id)
    bh = {k: s5[k][b[sel]] for k in keep['PartType5']}
    bh['BH_Mass'] = S['smass'][b[sel]]
    bh['BH_Mdot_Msun_yr'], bh['MdotSpan_Myr'] = mdot[sel], span[sel]

    def write(p, with_mdot):
        with h5py.File(p, 'w') as f:
            for gname, at in attrs.items():
                gg = f.create_group(gname)
                for k, v in at.items():
                    gg.attrs[k] = v
            n = np.array([len(g['Masses']), 0, 0, 0, len(stars['Masses']), len(bh['Masses'])], 'i4')
            H = f['Header'].attrs
            H['NumPart_ThisFile'] = n
            H['NumPart_Total'] = n.astype('u4')
            H['NumPart_Total_HighWord'] = np.zeros(6, 'u4')
            H['NumFilesPerSnapshot'] = np.int32(1)
            H['MassTable'] = np.zeros(6)
            f.attrs['source'] = base + '*.hdf5'
            f.attrs['sink_pickle'] = os.path.realpath(PKL)
            f.attrs['central_bh_id'] = o.bh_id
            f.attrs['half_kpc'], f.attrs['mdot_window_Myr'] = o.half, o.window
            f.attrs['centre_code'] = CEN
            for t, dd in (('PartType0', g), ('PartType4', stars), ('PartType5', bh)):
                for k, v in dd.items():
                    x = f.create_dataset(t + '/' + k, data=v)
                    if t == 'PartType0':
                        for ak, av in dsattrs.get(k, {}).items():
                            x.attrs[ak] = av
            if with_mdot is not None:
                f['PartType5/BH_Mdot'] = with_mdot

    tmp = out + '.tmp.hdf5'
    write(tmp, None)
    import yt
    yt.set_log_level(40)
    ds = yt.load(tmp)
    fac = float(ds.quan(1, 'Msun/yr').to('code_mass/code_time').value)  # yt's own units, as arepo2pd will use
    print('1 Msun/yr = %.6g code_mass/code_time' % fac)
    write(out, bh['BH_Mdot_Msun_yr'] * fac)
    for x in (tmp, tmp + '.ewah', tmp + '.index6_5.ewah'):
        if os.path.exists(x):
            os.remove(x)
    print('wrote', out, os.path.getsize(out) / 1e6, 'MB')


main()
