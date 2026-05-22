"""
Creates the dataset/ directory tree expected by sonar.py using symlinks.
No files are copied, so almost no extra disk space is used.

Run once from the project root:
    python setup_sonar_dataset.py
"""
import os, sys, h5py

DESKTOP = os.path.expanduser('~/Desktop')
DATASET = os.path.join(os.path.dirname(__file__), 'dataset')

# ── paths on Desktop ──────────────────────────────────────────────────────────
H5_REAL      = os.path.join(DESKTOP, 'SASSED_128.h5')   # real sonar (N,3,128,128)
SYN_DIR      = os.path.join(DESKTOP, 'sonar_synthetic')  # 5000 clean PNGs

# ── target dirs inside dataset/ ───────────────────────────────────────────────
REAL_DIR = os.path.join(DATASET, 'sonar', 'real')
SYN_LINK = os.path.join(DATASET, 'sonar', 'synthetic')
KLSG_DIR = os.path.join(DATASET, 'sonar', 'klsg')

# ─────────────────────────────────────────────────────────────────────────────

def symlink(src, dst):
    src = os.path.abspath(src)
    if os.path.exists(dst) or os.path.islink(dst):
        print(f'  exists → {dst}')
        return
    os.symlink(src, dst)
    print(f'  linked {src} → {dst}')


def verify_h5(path):
    with h5py.File(path, 'r') as f:
        keys = list(f.keys())
        if 'images' not in keys:
            print(f'WARNING: {path} has no "images" key. Found: {keys}')
            return False
        shape = f['images'].shape
        print(f'  {os.path.basename(path)}: images shape = {shape}')
        if len(shape) != 4 or shape[1] != 3 or shape[2] != 128 or shape[3] != 128:
            print(f'  WARNING: expected (N, 3, 128, 128), got {shape}')
    return True


def main():
    print('\n=== Setting up sonar dataset ===\n')

    # 1. verify source data
    if not os.path.exists(H5_REAL):
        sys.exit(f'ERROR: real sonar h5 not found: {H5_REAL}')
    if not os.path.isdir(SYN_DIR):
        sys.exit(f'ERROR: synthetic PNG folder not found: {SYN_DIR}')

    print('Verifying SASSED_128.h5 ...')
    verify_h5(H5_REAL)
    n_syn = len([f for f in os.listdir(SYN_DIR) if f.endswith('.png')])
    print(f'Synthetic PNGs found: {n_syn}')

    # 2. create directory skeleton
    os.makedirs(REAL_DIR, exist_ok=True)
    os.makedirs(KLSG_DIR, exist_ok=True)
    print(f'\nCreated dirs: {REAL_DIR}, {KLSG_DIR}')

    # 3. symlink real h5 into real/ dir
    h5_link = os.path.join(REAL_DIR, os.path.basename(H5_REAL))
    print(f'\nLinking real h5:')
    symlink(H5_REAL, h5_link)

    # 4. symlink entire synthetic folder
    print(f'\nLinking synthetic folder:')
    symlink(SYN_DIR, SYN_LINK)

    # 5. KLSG: if klsg data exists on desktop, link it
    klsg_candidates = [
        os.path.join(DESKTOP, 'klsg'),
        os.path.join(DESKTOP, 'KLSG'),
        os.path.join(DESKTOP, 'klsg.h5'),
        os.path.join(DESKTOP, 'KLSG.h5'),
    ]
    klsg_found = False
    for cand in klsg_candidates:
        if os.path.exists(cand):
            dst = os.path.join(KLSG_DIR, os.path.basename(cand))
            symlink(cand, dst)
            klsg_found = True
            break
    if not klsg_found:
        print('\nNOTE: No KLSG test data found on Desktop. Place KLSG images '
              f'(h5 or png) in:\n  {KLSG_DIR}')

    print('\n=== Dataset setup complete ===')
    print(f'  Real:      {REAL_DIR}')
    print(f'  Synthetic: {SYN_LINK}')
    print(f'  KLSG:      {KLSG_DIR}')
    print('\nNext steps → see run_sonar.sh\n')


if __name__ == '__main__':
    main()
