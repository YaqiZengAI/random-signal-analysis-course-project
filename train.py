import argparse
from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
FRANCA_DIR = 'Franca-d4fd1839dcbe707d0926d90de45be02cbf8d7efd'
FLOW_DIR = 'U2FLOW-152bb38d90621c34902943763c00a77ecef8725f'


def run(module, *args):
    subprocess.run(
        [sys.executable, '-m', module, *map(str, args)],
        cwd=ROOT,
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(description='Train and calibrate the PCLF center-localization model.')
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data')
    parser.add_argument('--assets', type=Path, default=ROOT / 'assets')
    parser.add_argument('--output', type=Path, help='New directory for model checkpoints and calibration.')
    parser.add_argument('--seed', type=int, default=17)
    parser.add_argument('--interval-hours', type=int, choices=(1, 2, 3), default=1)
    parser.add_argument('--device', help='CPU or CUDA device. The model selects a device by default.')
    args = parser.parse_args()

    data = args.data_root.resolve()
    sequence = data / f'Multiple_frames_{6 * args.interval_hours}h'
    if not (data / 'RSMC_Best_Track_Data' / 'bst_all.txt').is_file() or not any(
        sequence.glob('*_two_class_labels/two_class_target_manifest.csv')
    ):
        parser.error(f'请将课程数据放入 {data}，或通过 --data-root 指定数据目录。')

    stamp = datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    output = (args.output or ROOT / 'runs' / f'course-{stamp}').resolve()
    try:
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error(f'请选择新的输出目录。当前路径已存在 {output}')

    os.environ.setdefault('OMP_NUM_THREADS', '2')
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    assets = args.assets.resolve()
    franca_repo, flow_repo = assets / FRANCA_DIR, assets / FLOW_DIR
    franca_weights, flow_weights = assets / 'franca.pth', assets / 'sintel.pth'
    franca_options, flow_options, repos = [], [], []
    if franca_repo.is_dir():
        franca_options.extend(['--repo', franca_repo])
        repos.extend(['--franca-repo', franca_repo])
    if flow_repo.is_dir():
        flow_options.extend(['--upstream-repo', flow_repo])
        repos.extend(['--flow-repo', flow_repo])
    if franca_weights.is_file():
        franca_options.extend(['--checkpoint', franca_weights])
    if flow_weights.is_file():
        flow_options.extend(['--weights', flow_weights])

    device = ['--device', args.device] if args.device else []
    shared = ['--data-root', data, '--interval-hours', args.interval_hours, '--seed', args.seed, *device]
    motion, nested, probe, center = [output / f'{stage}.pt' for stage in ('motion', 'nested', 'probe', 'center')]
    cache = ['--cache-dir', output / 'inversion-cache', *repos]
    # Adapt the motion and appearance branches to infrared imagery.
    run('modules.adapt_motion', *shared, *flow_options, '--output', motion)
    run('modules.adapt_morphology', 'nest', *shared, *franca_options, '--output', nested)
    run('modules.adapt_morphology', 'probe', *shared, *franca_options, '--init', nested, '--output', probe)
    run('modules.runner', 'train', *shared, *cache,
        '--morph-checkpoint', probe, '--motion-checkpoint', motion, '--output', center)
    # Fit region thresholds on the calibration split.
    run('modules.runner', 'calibrate', '--data-root', data, '--checkpoint', center, *device, *cache,
        '--output', output / 'calibration')


if __name__ == '__main__':
    main()

