"""Run the pinned mini LibriSpeech GMM and chain2 recipes with a CPU kaldi-rust wheel."""
import argparse
import hashlib
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import sysconfig
import tempfile

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parents[2] / 'tools'
sys.path.insert(0, str(TOOLS))
from recipe_runtime import OPENFST
from run_mini_librispeech import REVISION, RUN_SHA256, rust_entry_points, upstream_tools

STAGES = [0, 1, 2, 3, 4, 5, 6, 10, 11, 12, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24]
PINS = {'run.sh': RUN_SHA256,
        'local/nnet3/run_ivector_common.sh': '64b82f0b15bf3981822bd9b7879a2e5bae7883dc04313807097d3e1ef99abf3f',
        'local/chain2/tuning/run_tdnn_1a.sh': 'a9bb240dcdc998d8bf08ec33804791a6ad85974e99c6c1fbc0d137695745b4f8'}
REQUIRED = {
    0: 'compute-mfcc-feats gmm-est gmm-est-fmllr arpa2fst arpa-to-const-arpa',
    1: 'compute-mfcc-feats', 2: 'gmm-align-compiled', 3: 'compute-mfcc-feats',
    4: 'matrix-sum apply-cmvn-online est-pca gmm-global-init-from-feats gmm-gselect gmm-global-acc-stats gmm-global-sum-accs gmm-global-est',
    5: 'gmm-global-to-fgmm gmm-global-get-post ivector-extractor-init ivector-extractor-acc-stats ivector-extractor-sum-accs ivector-extractor-est',
    6: 'ivector-extract-online2', 11: 'gmm-latgen-faster', 12: 'acc-tree-stats build-tree convert-ali',
    14: 'tree-info nnet3-init', 15: 'copy-transition-model nnet3-info', 16: 'chain-est-phone-lm chain-make-den-fst',
    17: 'lattice-align-phones chain-get-supervision nnet3-chain-get-egs',
    18: 'nnet3-chain-shuffle-egs', 20: 'nnet3-chain-acc-lda-stats sum-lda-accs nnet-get-feature-transform', 21: 'nnet3-init nnet3-am-init',
    22: 'fsttablecompose fstdeterminizestar fstminimizeencoded fstcomposecontext make-h-transducer add-self-loops fstconvert',
    23: 'nnet3-chain-train2 nnet3-average nnet3-chain-combine2 nnet3-chain-copy-egs nnet3-chain-merge-egs nnet3-chain-shuffle-egs nnet3-copy nnet3-am-init nnet3-latgen-faster-parallel compute-wer',
    24: 'compute-wer',
}


def conda_path(path):
    path = Path(path).resolve()
    return any((p/'conda-meta').is_dir() for p in [path, *path.parents])


def arguments():
    p = argparse.ArgumentParser(prog='chain2/run.sh', description=__doc__, epilog='Stages and prerequisites are listed in the adjacent README.md.')
    p.add_argument('kaldi_source', type=Path, help=f'Kaldi source checkout at {REVISION}')
    p.add_argument('download_cache', type=Path, help='shared OpenSLR 31 audio and OpenSLR 11 language files')
    p.add_argument('work_dir', type=Path, help='new directory for stage 0, same directory for restarts')
    p.add_argument('--stage', type=int, choices=STAGES, default=0, help='first stage, inclusive (default 0)')
    p.add_argument('--stop-stage', type=int, choices=STAGES, default=24, help='last stage, inclusive (default 24)')
    p.add_argument('--resume-sat-stage', type=int, choices=range(3,8), help='restart a prepared GMM run at original stage 3–7')
    p.add_argument('--max-jobs', type=int, default=4, help='concurrent preparation jobs per job array (default 4)')
    p.add_argument('--extractor-jobs', type=int, default=2, help='concurrent 8-thread extractor job groups (default 2)')
    p.add_argument('--training-jobs', type=int, default=2, help='concurrent TDNN training jobs (default 2)')
    p.add_argument('--optimizer', choices=('natural-gradient','sgd'), default='natural-gradient',
                   help='CPU update rule (default natural-gradient)')
    p.add_argument('--decode-threads', type=int, default=4)
    p.add_argument('--blas-threads', type=int, default=1)
    p.add_argument('--check', action='store_true', help='validate source, installed wheel, tools and starting inputs, then exit')
    a = p.parse_args()
    if a.stage > a.stop_stage or (a.resume_sat_stage and a.stage != 0):
        p.error('choose an ordered stage range and use --resume-sat-stage with --stage 0')
    if min(a.max_jobs,a.extractor_jobs,a.training_jobs,a.decode_threads,a.blas_threads) <= 0:
        p.error('thread and job counts must be positive')
    for n in ('kaldi_source','download_cache','work_dir'):
        path = getattr(a, n).expanduser().resolve()
        if any(c.isspace() for c in str(path)):
            p.error(f'the upstream scripts require paths without whitespace: {path}')
        setattr(a,n,path)
    return a


def initial_files(stage, training_dir):
    tdnn = 'exp/chain2/tdnn1a_sp/'
    base = 'data/train_clean_5_sp'
    return {1:['data/train_clean_5/feats.scp','exp/tri3b/final.mdl','data/dev_clean_2/wav.scp'],
            2:[base+'/feats.scp','exp/tri3b/final.mdl'],3:[base+'/wav.scp','data/dev_clean_2/wav.scp'],
            4:[base+'_hires/feats.scp'],5:['exp/nnet3/diag_ubm/final.dubm',base+'_hires/feats.scp'],
            6:['exp/nnet3/extractor/final.ie',base+'_hires/feats.scp','data/dev_clean_2_hires/feats.scp'],
            10:['data/lang/L.fst','data/lang/phones/silence.csl'],11:[base+'/feats.scp','data/lang/L.fst','exp/tri3b/final.mdl'],
            12:['data/lang_chain/topo','exp/tri3b_ali_train_clean_5_sp/ali.1.gz'],14:['exp/chain2/tree_sp/tree'],
            15:[tdnn+'configs/ref.raw','exp/chain2/tree_sp/final.mdl'],16:[tdnn+'init/default_trans.mdl','exp/tri3b/ali.1.gz'],
            17:[tdnn+'den_fsts/default.den.fst','exp/chain2/tri3b_train_clean_5_sp_lats/lat.1.gz','exp/nnet3/ivectors_train_clean_5_sp_hires/ivector_online.scp'],
            18:[tdnn+'raw_egs/info.txt'],19:[tdnn+'processed_egs/info.txt'],20:[tdnn+'egs/train.1.scp'],
            21:[tdnn+'configs/final.config',tdnn+'init/default_trans.mdl'],
            22:['data/lang_test_tgsmall/G.fst','data/lang_test_tgsmall/L_disambig.fst','exp/chain2/tree_sp/final.mdl'],
            23:[tdnn+'init/default.raw',tdnn+'init/default_trans.mdl',tdnn+'egs/train.1.scp',tdnn+'egs/train.2.scp',
                tdnn+'egs/misc/default.den.fst',tdnn+'egs/train_subset.scp',tdnn+'egs/heldout_subset.scp',
                'exp/chain2/tree_sp/graph_tgsmall/HCLG.fst','exp/chain2/tree_sp/graph_tgsmall/words.txt',
                'data/dev_clean_2_hires/feats.scp','data/dev_clean_2_hires/text','exp/nnet3/ivectors_dev_clean_2_hires/ivector_online.scp'],
            24:[training_dir/'dev.lat.gz',training_dir/'dev.words.int','data/lang_test_tgsmall/G.fst','data/lang_test_tgsmall/words.txt',
                'data/lang_test_tglarge/G.carpa','data/lang_test_tglarge/words.txt','data/dev_clean_2_hires/text']}.get(stage, [])


def host_tools(a, host_path):
    def find(*names):
        for name in names:
            path = shutil.which(name, path=host_path)
            if path and not conda_path(path):
                return Path(path).resolve()
        raise ValueError('required system utility missing: '+ ' or '.join(names))
    utilities = {'python':Path(sys.executable), 'python3':Path(sys.executable)}
    for name in ('bash','perl','gzip','gunzip'):
        utilities[name] = find(name)
    for name, stages in [('flac',(0,1,3)), ('sox',(1,3)), ('md5sum',(5,6))]:
        if any(a.stage <= n <= a.stop_stage for n in stages):
            utilities[name]=find(name)
    if a.stage == 0:
        find('wget','curl')
    if a.stage < 23:
        awk = find('gawk','awk')
        if a.stage <= 6 and a.stop_stage >= 1 and 'GNU Awk' not in subprocess.run([awk,'--version'],capture_output=True,text=True).stdout:
            raise ValueError('GNU awk is required; install gawk or put its awk executable first on PATH')
        utilities['awk'] = awk
    return utilities


def configure(folder, tools, entries, reserved):
    folder.mkdir(exist_ok=True,parents=True)
    missing = folder/'.unavailable'
    missing.write_text('#!/bin/sh\necho "Missing kaldi-rust wheel entry point: ${0##*/}" >&2\nexit 127\n')
    missing.chmod(0o755)
    links = {n:entries.get(n,missing) for n in reserved}
    links.update(tools, **{'run.pl':HERE/'run-local'})
    for name,target in links.items():
        dst = folder/name
        if dst.is_symlink() and os.readlink(dst) == str(target):
            continue
        link = folder/('.link-'+name)
        link.unlink(missing_ok=True)
        link.symlink_to(target)
        link.replace(dst)


def main():
    a = arguments()
    source = a.kaldi_source/'egs/mini_librispeech/s5'
    for name,digest in PINS.items():
        if hashlib.sha256((source/name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'expected {name} from Kaldi {REVISION}')
    if conda_path(sys.base_prefix) or conda_path(sys.executable):
        raise ValueError('select a wheel environment based on a system or python.org interpreter')
    host_path = os.pathsep.join(p for p in os.get_exec_path() if p and Path(p).is_absolute() and not conda_path(p))
    tools = host_tools(a, host_path)
    bin_dir = Path(sysconfig.get_path('scripts')).resolve()
    version, registrations = rust_entry_points(bin_dir)
    entries = {}
    for name, value in registrations.items():
        module, sep, method = value.partition(':')
        exe = bin_dir/name
        if sep and module.startswith('kaldi_rust.') and method.isidentifier() and exe.is_file() and os.access(exe,os.X_OK):
            with exe.open('rb') as f:
                if f'from {module} import {method}'.encode() in f.read(4096):
                    entries[name] = exe
    required = {name for s in STAGES if a.stage <= s <= a.stop_stage for name in REQUIRED.get(s,'').split()}
    if missing := sorted(required-entries.keys()):
        raise ValueError(f'wheel {version} is missing commands: '+', '.join(missing))
    reserved = set(OPENFST).union(entries, *upstream_tools(a.kaldi_source).values())
    recipe = a.work_dir/'egs/mini_librispeech/s5'
    training_dir = Path('exp/chain2/tdnn1a_sp') / ('training-cpu' if a.optimizer == 'natural-gradient' else 'training-cpu-sgd')
    if a.stage == 0:
        if a.resume_sat_stage and not (a.work_dir/'result.json').is_file():
            raise ValueError('--resume-sat-stage requires the existing GMM result.json')
        if not a.resume_sat_stage and a.work_dir.exists():
            raise ValueError('stage 0 needs a new work directory; select the next --stage to restart')
    for name in initial_files(a.stage, training_dir):
        if not (recipe/name).is_file():
            raise ValueError(f'stage {a.stage} requires {recipe/name}')
    print(f'Kaldi {REVISION}, kaldi-rust {version}, stages {a.stage} through {a.stop_stage}', flush=True)
    if a.check:
        return
    env = dict(os.environ, LC_ALL='C', PYTHONUNBUFFERED='1', CHAIN2_EGS_JOBS=str(a.max_jobs),
               CHAIN2_EXTRACTOR_JOBS=str(a.extractor_jobs))
    for var in ('PYTHONPATH','PYTHONHOME','CONDA_PREFIX','CONDA_DEFAULT_ENV'):
        env.pop(var,None)
    if a.stage == 0:
        with tempfile.TemporaryDirectory(prefix='kaldi-rust-chain2-') as tmp:
            guard = Path(tmp)/'bin'
            configure(guard, tools, entries, reserved)
            env.update(PATH=f'{guard}:{host_path}', CHAIN2_LOCK_DIR=tmp)
            cmd = [sys.executable,TOOLS/'run_mini_librispeech.py','--backend','rust','--kaldi-root',a.kaldi_source,
                   '--bin-dir',bin_dir,'--data',a.download_cache,'--work-dir',a.work_dir,'--stop-stage','7','--max-jobs',str(a.max_jobs)]
            if a.resume_sat_stage:
                cmd.extend(['--resume-stage',str(a.resume_sat_stage)])
            subprocess.run(cmd,env=env,check=True)
    runtime = a.work_dir/'chain2-runtime'
    guard = runtime/'bin'
    configure(guard,tools,entries,reserved)
    path = os.pathsep.join(map(str,[guard,recipe/'utils',recipe,host_path]))
    env.update(PATH=path,KALDI_ROOT=str(a.work_dir),CHAIN2_LOCK_DIR=str(runtime))
    keys = ['KALDI_ROOT','PATH','LC_ALL','PYTHONUNBUFFERED','CHAIN2_LOCK_DIR','CHAIN2_EXTRACTOR_JOBS','CHAIN2_EGS_JOBS']
    (recipe/'path.sh').write_text('unset PYTHONPATH PYTHONHOME\n' + ''.join(f'export {k}={shlex.quote(env[k])}\n' for k in keys))
    runner = f'run.pl --max-jobs-run {a.max_jobs}'
    (recipe/'cmd.sh').write_text(''.join(f'export {k}={shlex.quote(runner)}\n' for k in ('train_cmd','decode_cmd','cuda_cmd','mkgraph_cmd')))

    def stage(n):
        return a.stage <= n <= a.stop_stage

    def run(*cmd):
        print(shlex.join(map(str,cmd)),flush=True)
        subprocess.run(cmd,cwd=recipe,env=env,check=True)

    if a.stage <= 6 and a.stop_stage >= 1:
        script = (source/'local/nnet3/run_ivector_common.sh').read_text()
        # The pinned script has a first stage but no last stage. Limit its six original blocks.
        for n in range(1,7):
            test = f'if [ $stage -le {n} ]; then'
            if script.count(test) != 1:
                raise ValueError(f'unrecognized upstream i-vector stage {n}')
            script = script.replace(test,f'if [ $stage -le {n} ] && [ {n} -le {a.stop_stage} ]; then')
        bounded = runtime/'run_ivector_common.sh'
        bounded.write_text(script)
        run('bash',bounded,'--stage',str(max(1,a.stage)))
    if stage(10):
        lang = recipe/'data/lang'
        lang_chain = recipe/'data/lang_chain'
        with tempfile.TemporaryDirectory(dir=lang.parent,prefix='.topo-') as tmp:
            copy = Path(tmp)/'lang_chain'
            shutil.copytree(lang,copy)
            with (copy/'topo').open('wb') as out:
                subprocess.run([recipe/'steps/nnet3/chain/gen_topo.py',(lang/'phones/nonsilence.csl').read_text().strip(),
                                (lang/'phones/silence.csl').read_text().strip()],cwd=recipe,env=env,stdout=out,check=True)
            if lang_chain.exists():
                for name in ('topo','phones.txt','L.fst'):
                    if (copy/name).read_bytes() != (lang_chain/name).read_bytes():
                        raise ValueError(f'existing {lang_chain/name} differs from the original stage 10 input')
            else:
                copy.rename(lang_chain)
    if stage(11):
        run('steps/align_fmllr_lats.sh','--nj','75','--cmd',runner,'data/train_clean_5_sp','data/lang',
            'exp/tri3b','exp/chain2/tri3b_train_clean_5_sp_lats')
    if stage(12):
        run('steps/nnet3/chain/build_tree.sh','--frame-subsampling-factor','3','--context-opts','--context-width=2 --central-position=1',
            '--cmd',runner,'3500','data/train_clean_5_sp','data/lang_chain','exp/tri3b_ali_train_clean_5_sp','exp/chain2/tree_sp')
    if a.stage <= 21 and a.stop_stage >= 14:
        run('bash',TOOLS/'prepare_chain2_training_examples.sh',str(max(a.stage,14)),str(min(a.stop_stage,21)))
    if stage(22):
        run('utils/mkgraph.sh','--self-loop-scale','1.0','data/lang_test_tgsmall','exp/chain2/tree_sp','exp/chain2/tree_sp/graph_tgsmall')
    if stage(23):
        run(sys.executable,TOOLS/'train_chain2_cpu.py','--recipe',recipe,'--bin-dir',bin_dir,'--optimizer',a.optimizer,
            '--output',training_dir,'--max-jobs',str(a.training_jobs),
            '--decode-threads',str(a.decode_threads),'--blas-threads',str(a.blas_threads))
    if stage(24):
        run(sys.executable,TOOLS/'score_chain2_dev.py','--recipe',recipe,'--decode-dir',recipe/training_dir)


if __name__ == '__main__':
    try:
        main()
    except (ValueError,OSError,subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
