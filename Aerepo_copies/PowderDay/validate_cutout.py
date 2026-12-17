import sys,importlib.util,types,numpy as np,h5py,warnings,os,tempfile

def validate_generic(path, bh_id=None, half=None):
    required = {
        'PartType0': ('Coordinates', 'Masses', 'Density', 'InternalEnergy', 'ParticleIDs', 'Velocities', 'SneTracerField', 'GFM_Metallicity', 'StarFormationRate'),
        'PartType4': ('Coordinates', 'Masses', 'Velocities', 'ParticleIDs', 'GFM_Metallicity', 'GFM_StellarFormationTime'),
        'PartType5': ('Coordinates', 'Masses', 'Velocities', 'ParticleIDs', 'BH_Mass', 'BH_Mdot'),
    }
    with h5py.File(path, 'r') as cutout:
        header = cutout['Header'].attrs
        if int(header['NumFilesPerSnapshot']) != 1:
            raise ValueError('cutout must contain exactly one snapshot file')
        center = np.asarray(cutout.attrs['centre_code'], dtype=float)
        box_half = float(cutout.attrs['half_kpc'])
        if center.shape != (3,) or not np.isfinite(center).all() or not np.isfinite(box_half) or box_half <= 0:
            raise ValueError('invalid cutout centre or half-width')
        if half is not None and not np.isclose(box_half, half):
            raise ValueError('cutout half-width does not match the requested Powderday zoom_box_len')
        parameters = cutout['Parameters'].attrs if 'Parameters' in cutout else header
        hubble = float(parameters.get('HubbleParam', header.get('HubbleParam')))
        scale = float(header['Time'])
        if not np.isfinite(hubble) or hubble <= 0 or not np.isfinite(scale) or scale <= 0:
            raise ValueError('invalid snapshot cosmology')
        extent = box_half * hubble / scale
        for group_name, fields in required.items():
            group = cutout[group_name]
            expected = int(header['NumPart_ThisFile'][int(group_name[-1])])
            for field in fields:
                values = group[field][:]
                if len(values) != expected or not np.isfinite(values).all():
                    raise ValueError(f'{group_name}/{field} has an invalid length or non-finite values')
            if expected and np.any(np.abs(group['Coordinates'][:] - center) > extent * (1 + 1e-6)):
                raise ValueError(f'{group_name} contains particles outside the cutout')
            if len(np.unique(group['ParticleIDs'][:])) != expected:
                raise ValueError(f'{group_name} contains duplicate particle IDs')
        gas = cutout['PartType0']
        stars = cutout['PartType4']
        black_holes = cutout['PartType5']
        if not len(gas['Masses']) or not len(stars['Masses']) or np.any(gas['Masses'][:] <= 0):
            raise ValueError('cutout must contain gas with positive mass and stars')
        if (np.any(gas['GFM_Metallicity'][:] < 0) or np.any(gas['GFM_Metallicity'][:] >= 1)
                or not np.allclose(gas['GFM_Metallicity'][:], gas['SneTracerField'][:] / gas['Masses'][:])
                or np.any(gas['StarFormationRate'][:] != 0)):
            raise ValueError('invalid gas metallicity')
        formation = stars['GFM_StellarFormationTime'][:]
        if np.any(formation <= 0) or np.any(formation > scale * (1 + 1e-6)) or np.any(stars['GFM_Metallicity'][:] < 0):
            raise ValueError('invalid stellar formation time or metallicity')
        if len(black_holes['ParticleIDs']) == 0 or np.any(black_holes['BH_Mass'][:] <= 0) or np.any(black_holes['BH_Mdot'][:] <= 0):
            raise ValueError('cutout must contain accreting black holes with positive masses')
        if bh_id is not None and int(black_holes['ParticleIDs'][0]) != bh_id:
            raise ValueError('first black hole does not match the selected BH ID')
        if not np.allclose(black_holes['Coordinates'][0], center, rtol=0, atol=1e-5):
            raise ValueError('cutout is not centred on its first black hole')
        print(f'Validated {path}: gas={len(gas["Masses"])}, stars={len(stars["Masses"])}, BHs={len(black_holes["Masses"])}')

def validate_reader(path, repo):
    import yt
    sys.path.insert(0, os.path.abspath(repo))
    # Importing powderday runs ASCIItools, which reads <param_dir> <master> <model> from sys.argv.
    with tempfile.TemporaryDirectory(prefix='pd_validate_') as param_dir:
        # Powderday modules read many cfg.par values at import, so start from the checkout's own templates.
        for name, extra in (('master', 'pd_source_dir = %r\nadd_neb_emission = False\n' % (os.path.abspath(repo) + os.sep)),
                            ('model', '')):
            template = os.path.join(os.path.abspath(repo), 'parameters_%s.py' % name)
            with open(template) as src, open(os.path.join(param_dir, 'pd_validate_%s.py' % name), 'w') as dst:
                dst.write(src.read() + '\n' + extra)
        saved_argv = sys.argv
        sys.argv = [saved_argv[0], param_dir, 'pd_validate_master', 'pd_validate_model']
        try:
            import powderday.config as cfg
            from powderday.front_ends import arepo2pd
        finally:
            sys.argv = saved_argv

    cfg.par = types.SimpleNamespace(
        otf_extinction=False, dust_grid_type='dtm', dusttometals_ratio=0.4,
        solar=0.02, BH_SED=False,
    )
    yt.set_log_level(40)
    ds = arepo2pd.arepo_field_add(os.path.abspath(path), ds=None)
    if ds.dataset_type != 'arepo_hdf5':
        raise ValueError(f'Powderday identified an unexpected dataset type: {ds.dataset_type}')
    data = ds.all_data()
    fields = (
        ('gas', 'masses'), ('gas', 'density'), ('gas', 'metals'), ('gas', 'sfr'),
        ('gas', 'smoothinglength'), ('gas', 'coordinates'), ('gas', 'fh2'),
        ('metal', 'dens'), ('PartType0', 'metalmass'), ('dust', 'mass'),
        ('star', 'masses'), ('star', 'metals'), ('star', 'coordinates'),
        ('star', 'formationtime'), ('stellar', 'ages'),
    )
    for field in fields:
        values = data[field]
        if not len(values) or not np.isfinite(values).all():
            raise ValueError(f'Powderday field {field} is empty or contains non-finite values')
        print(f'Validated Powderday field {field}: {values.shape} {values.units}')

if '--cutout' in sys.argv:
    import argparse
    parser = argparse.ArgumentParser(description='Validate a SEEDZ cutout before running Powderday.')
    parser.add_argument('--cutout', required=True)
    parser.add_argument('--bh-id', type=int)
    parser.add_argument('--half', type=float)
    parser.add_argument('--reader-repo', help='also validate derived fields using this Powderday checkout')
    arguments = parser.parse_args()
    validate_generic(arguments.cutout, arguments.bh_id, arguments.half)
    if arguments.reader_repo:
        validate_reader(arguments.cutout, arguments.reader_repo)
    sys.exit(0)

F=os.environ.get('CUTOUT','cutouts/seedz_156_5kpc.hdf5')
S='seedz_checks/'; h=.674; U=1e10/h
f=h5py.File(F,'r'); ids=np.load(S+'ids.npz'); mt=np.load(S+'match.npz')['r4']
print('header',{k:f['Header'].attrs[k] for k in ('NumPart_ThisFile','NumFilesPerSnapshot','Redshift','BoxSize')})
g=f['PartType0']; s=f['PartType4']; b=f['PartType5']
cen=f.attrs['centre_code']; L=5*11*h
# independent recount from ids.npz
for k,c,m in (('P4',ids['c4'],ids['m4']),('P5',ids['c5'],ids['m5'])): q=(abs(c-cen)<L).all(1); print(k,'ids.npz in box',q.sum(),'%.4g Msun'%(m[q].sum()*U))
fp=s['FromPartType5'][:]; print('stars P4-origin',(fp==0).sum(),'%.4g'%(s['Masses'][:][fp==0].sum()*U),'P5-origin',(fp==1).sum(),'%.4g'%(s['Masses'][:][fp==1].sum()*U))
Z=g['GFM_Metallicity'][:]; M=g['Masses'][:]
print('gas',Z.size,'Z min/med/99/max',Z.min(),np.median(Z),np.percentile(Z,99),Z.max(),'mw',(Z*M).sum()/M.sum())
print('gas Z>0.1',(Z>.1).sum(),'mass frac',M[Z>.1].sum()/M.sum())
# formation time vs pickle
d=dict(zip(mt[:,0].astype('i8'),mt[:,2])); i4=s['ParticleIDs'][:][fp==0].astype('i8'); tf=s['GFM_StellarFormationTime'][:]
p=np.array([d[int(i)] for i in i4]); print('P4 tform vs pickle max abs diff',abs(tf[fp==0]-p).max(),'ids unique',len(set(s['ParticleIDs'][:]))==len(fp))
zs=s['GFM_Metallicity'][:]; print('star Z pct(0,1,50,99,100)',np.percentile(zs,[0,1,50,99,100]))
from yt.utilities.cosmology import Cosmology
co=Cosmology(hubble_constant=h,omega_matter=.315,omega_lambda=.685)
age=co.t_from_z(10.).in_units('Myr').v-co.t_from_z(1/tf-1).in_units('Myr').v
ms=s['Masses'][:]*U
print('age Myr pct',np.percentile(age,[0,1,50,99,100]),'mass <10 Myr %.3g, <3 Myr %.3g Msun'%(ms[age<10].sum(),ms[age<3].sum()))
md=b['BH_Mdot_Msun_yr'][:]; mb=b['BH_Mass'][:]*U; dyn=b['Masses'][:]*U
edd=md*0.1*5.67e46/(1.26e38*mb)
print('BH',len(md),'first',b['ParticleIDs'][0],'Mdot',md[0],'M %.4g'%mb[0],'Edd(eta .1)',edd[0],'StellarMass/Masses',np.percentile(mb/dyn,[0,50,100]))
print('Mdot sum',md.sum(),'top5',md[:6],'span Myr',np.percentile(b['MdotSpan_Myr'][:],[0,1,50,100]),'n span<0.9',(b['MdotSpan_Myr'][:]<.9).sum(),'Edd>1',(edd>1).sum(),'max',edd.max())
o=np.argsort(-md)[:6]; print([(int(b['ParticleIDs'][i]),'%.3g'%md[i],'%.3g'%mb[i],'%.2f'%edd[i]) for i in o])
import yt; yt.set_log_level(40)
sys.path.insert(0,os.path.abspath('powderday'))
import powderday; print('powderday from',powderday.__file__)
import powderday.config as cfg
cfg.par=types.SimpleNamespace(otf_extinction=False,dust_grid_type='dtm',dusttometals_ratio=.4,solar=.02,BH_SED=True,BH_model='Hopkins',BH_var=False,BH_eta=.1,BH_epsilon=1.0)
from powderday.front_ends import arepo2pd
print('arepo2pd',arepo2pd.__file__)
ds=arepo2pd.arepo_field_add(os.path.abspath(F),ds=None); print(type(ds).__name__,ds.dataset_type,'cosmo',ds.cosmological_simulation)
reg=ds.region(center=list(cen),left_edge=cen-L,right_edge=cen+L)
for k in (('gas','masses'),('gas','density'),('gas','metals'),('gas','sfr'),('gas','smoothinglength'),('metal','dens'),('dust','mass'),('gas','coordinates'),('star','masses'),('star','metals'),('star','coordinates'),('stellar','ages'),('bh','luminosity'),('bh','coordinates'),('star','formationtime'),('gas','fh2'),('PartType0','metalmass'),('bh','nu'),('bh','sed')):
    try: v=reg[k]; print(k,v.shape,v.units,float(v.min()),float(v.max()),'nan',int(np.isnan(v).sum()))
    except Exception as e: print('FAIL',k,type(e).__name__,e)
print('dust mass Msun',float(reg['dust','mass'].sum().to('Msun')),' expect',.4*(Z*M).sum()*U)
print('bh L0 erg/s',float(reg['bh','luminosity'][0]),' expect',0.1*md[0]*5.67e46)
