import os
import pickle
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from powderday_runner import prepare_seedz_cutout, run_powderday


class SeedzWorkflowTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.run = self.root / "run"
        snapdir = self.run / "snapdir_001"
        snapdir.mkdir(parents=True)
        self.sink_pickle = self.root / "sink_particle.pkl"
        with self.sink_pickle.open("wb") as handle:
            pickle.dump({"data": {30: {"evolution": {
                0.49: {"Time": 0.49, "Type": 3, "StellarMass": 1.0, "MergerMass": 0.1},
            }}}}, handle)

        with h5py.File(snapdir / "snap_001.0.hdf5", "w") as snapshot:
            header = snapshot.create_group("Header").attrs
            header["NumFilesPerSnapshot"] = 1
            header["Time"] = 0.5
            header["Redshift"] = 1.0
            header["HubbleParam"] = 0.674
            header["Omega0"] = 0.315
            header["OmegaLambda"] = 0.685
            for particle_type, ids in ((0, [1]), (4, [10]), (5, [20, 30])):
                group = snapshot.create_group(f"PartType{particle_type}")
                count = len(ids)
                group["ParticleIDs"] = ids
                group["Coordinates"] = np.tile([100.0, 100.0, 100.0], (count, 1))
                group["Velocities"] = np.zeros((count, 3))
                group["Masses"] = np.ones(count)
                if particle_type == 0:
                    group["Density"] = np.ones(count)
                    group["InternalEnergy"] = np.ones(count)
                    group["SneTracerField"] = np.full(count, 0.01)
                    group["ChemicalAbundances"] = np.ones((count, 2))

        dtype = np.dtype({
            "names": ["mass", "tform", "id", "type", "Z", "smass", "mmass"],
            "formats": ["f8", "f8", "i8", "i4", "f8", "f8", "f8"],
            "offsets": [72, 96, 104, 124, 144, 152, 160], "itemsize": 3400,
        })
        for number, time, records in (
            (0, 0.49, [(10, 2, 0.2, 0.1, 0.0, 0.0)]),
            (1, 0.5, [(20, 2, 0.4, 0.2, 0.0, 0.0), (30, 3, 0.3, 0.0, 2.0, 0.1)]),
        ):
            sinks = np.zeros(len(records), dtype=dtype)
            for index, (sink_id, sink_type, tform, metallicity, mass, merger) in enumerate(records):
                sinks[index]["id"] = sink_id
                sinks[index]["type"] = sink_type
                sinks[index]["tform"] = tform
                sinks[index]["Z"] = metallicity
                sinks[index]["smass"] = mass
                sinks[index]["mmass"] = merger
            with (self.run / f"sink_snap_{number:03d}").open("wb") as handle:
                handle.write(np.float64(time).tobytes())
                handle.write(np.int32(len(sinks)).tobytes())
                handle.write(sinks.tobytes())

        (self.root / "yt.py").write_text(
            "def set_log_level(level): pass\n"
            "class Quantity:\n"
            "    value = 0.01\n"
            "    def to(self, units): return self\n"
            "class Dataset:\n"
            "    def quan(self, value, units): return Quantity()\n"
            "def load(path): return Dataset()\n"
        )

    def test_reader_validation_supplies_powderday_import_arguments(self):
        with patch.dict(os.environ, {"PYTHONPATH": str(self.root)}):
            cutout, _, _ = prepare_seedz_cutout(
                self.run, self.sink_pickle, 1, 30, self.root / "cutouts", validate_reader=False
            )
        package = self.root / "stub_repo" / "powderday"
        (package / "front_ends").mkdir(parents=True)
        (package / "__init__.py").write_text(
            "import sys\nsys.path.insert(0, sys.argv[1])\n"
            "par = __import__(sys.argv[2])\n__import__(sys.argv[3])\n"
            "par.pd_source_dir\n"
        )
        (self.root / "stub_repo" / "parameters_master.py").write_text("PAH = False\n")
        (self.root / "stub_repo" / "parameters_model.py").write_text("TCMB = 2.73\n")
        (package / "config.py").write_text("par = None\n")
        (package / "front_ends" / "__init__.py").write_text("")
        (package / "front_ends" / "arepo2pd.py").write_text(
            "import numpy as np\n"
            "class Values(np.ndarray):\n"
            "    units = 'dimensionless'\n"
            "class Data(dict):\n"
            "    def __missing__(self, key): return np.ones(2).view(Values)\n"
            "class Dataset:\n"
            "    dataset_type = 'arepo_hdf5'\n"
            "    def all_data(self): return Data()\n"
            "def arepo_field_add(path, ds=None): return Dataset()\n"
        )
        script = ROOT / "Aerepo_copies" / "PowderDay" / "validate_cutout.py"
        result = subprocess.run(
            [sys.executable, str(script), "--cutout", str(cutout), "--reader-repo", str(self.root / "stub_repo")],
            env={**os.environ, "PYTHONPATH": str(self.root)}, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Validated Powderday field", result.stdout)

    def test_raw_seedz_snapshot_is_rejected(self):
        snapshot = self.run / "snapdir_001" / "snap_001.0.hdf5"
        with self.assertRaisesRegex(ValueError, "prepare_seedz_cutout") as error:
            run_powderday(snapshot, self.root / "output")
        self.assertIn("PartType4/GFM_Metallicity", str(error.exception))
        self.assertFalse((self.root / "output").exists())

    def test_other_snapshots_are_not_rejected_as_seedz(self):
        snapshot = self.root / "other.hdf5"
        with h5py.File(snapshot, "w") as handle:
            handle.create_group("PartType0")
        with self.assertRaisesRegex(FileNotFoundError, "Powderday entry point"):
            run_powderday(snapshot, self.root / "output", powderday_repo=self.root / "missing")

    def test_build_validate_reuse_and_run(self):
        with patch.dict(os.environ, {"PYTHONPATH": str(self.root)}):
            cutout, center, redshift = prepare_seedz_cutout(
                self.run, self.sink_pickle, 1, 30, self.root / "cutouts", validate_reader=False
            )
            self.assertEqual(center, (100.0, 100.0, 100.0))
            self.assertEqual(redshift, 1.0)
            with h5py.File(cutout, "r") as handle:
                np.testing.assert_allclose(handle["PartType0/GFM_Metallicity"][:], [0.01])
                np.testing.assert_allclose(handle["PartType4/GFM_Metallicity"][:], [0.002, 0.004])
                self.assertEqual(int(handle["PartType5/ParticleIDs"][0]), 30)
                self.assertGreater(float(handle["PartType5/BH_Mdot"][0]), 0)
            self.assertEqual(prepare_seedz_cutout(
                self.run, self.sink_pickle, 1, 30, self.root / "cutouts", validate_reader=False
            )[0], cutout)

            repo = self.root / "powderday"
            repo.mkdir()
            (repo / "pd_front_end.py").write_text(
                "import sys\nfrom pathlib import Path\n"
                "sys.path.insert(0, sys.argv[1])\n"
                "par = __import__(sys.argv[2])\nmodel = __import__(sys.argv[3])\n"
                "assert par.zoom_box_len == 5 and not par.BH_SED\n"
                "assert (model.x_cent, model.y_cent, model.z_cent) == (100, 100, 100)\n"
                "assert model.snapshot_name.startswith('seedz_001_bh30')\n"
                "Path(model.outputfile + '.sed').touch()\n"
            )
            examples = ROOT / "ArepoYTAnalysis/PowderDay/pd_runs/seedz_156"
            sed = run_powderday(
                cutout, self.root / "output", powderday_repo=repo,
                parameters_master_template=examples / "parameters_master_seedz.py",
                parameters_model_template=examples / "parameters_model_seedz.py",
                center_code=center, master_overrides={"zoom_box_len": 5, "BH_SED": False},
            )
            self.assertTrue(sed.is_file())

            with h5py.File(cutout, "r+") as handle:
                handle["PartType0/GFM_Metallicity"][0] = 0.2
            with self.assertRaises(subprocess.CalledProcessError):
                prepare_seedz_cutout(self.run, self.sink_pickle, 1, 30, self.root / "cutouts", validate_reader=False)


if __name__ == "__main__":
    unittest.main()