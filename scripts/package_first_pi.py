"""Bundle only the named runtime files and detector assets for fresh installs."""
import os
import sys
import tarfile
from pathlib import Path

def build(target, runtime):
    files = [*runtime, 'scripts/install_arm_pi.sh', 'deploy/systemd/security-camera-web-user.service',
             'models/arm_yolo26n-0.2.0-py3-none-manylinux_2_41_aarch64.whl',
             'models/yolo26n_arm_960/manifest.json', 'models/yolo26n_arm_960/model.bin',
             'models/yolo26n_ncnn_model/model.ncnn.bin', 'models/yolo26n_ncnn_model/model.ncnn.param',
             'models/yolo26n_ncnn_model/metadata.yaml', 'models/yolo26n_ncnn_model/model_ncnn.py']
    tmp = target.with_suffix('.partial')
    with tarfile.open(tmp, 'w:gz', format=tarfile.USTAR_FORMAT) as archive:
        for name in files + ['scripts/setup_pi.sh']:
            path = Path(name)
            if not path.is_file() or path.is_symlink():
                raise ValueError(f'Missing or invalid installation file: {path}')
            archive.add(path, arcname='setup.sh' if name == 'scripts/setup_pi.sh' else name)
    os.replace(tmp, target)

if __name__ == '__main__':
    build(Path(sys.argv[1]), sys.argv[2:])
