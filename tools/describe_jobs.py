"""Titles, descriptions, families and variants for the tracked jobs (what the logs cannot tell).

Reads hpc/status/snapshot.json and writes, for every job, hpc/status/tracking/<jobId>.json (full tracking document)
and hpc/status/tracking_family/<jobId>.json (only family, variant, order: for updating documents that already exist).
Also writes hpc/status/families.json. A new kind of experiment needs a new branch in describe() and classify().
Run from the repo root: python3 tools/describe_jobs.py
"""
import json, os, re
jobs = json.load(open('hpc/status/snapshot.json'))['jobs']
CK = "models/2026-10-29_14-44-51_FBpretrain-walker (pretrained FB, walker)"

def flag(cmd, k, default=None):
    m = re.findall(r'(?:^|\s)%s=(\S+)' % re.escape(k), cmd)      # the last one wins, as in parse_kwargs
    return m[-1] if m else default

def abl(cmd):
    """Variant name of an E3 ablation (reinit_critic / lr / fb_target_tau overrides), '' if the command is a plain run."""
    parts = []
    if flag(cmd, 'reinit_critic') == '1':
        parts.append('F and actor re-initialised')
    if flag(cmd, 'lr') or flag(cmd, 'fb_target_tau'):
        parts.append('lr %s, tau %s' % (flag(cmd, 'lr', 'default'), flag(cmd, 'fb_target_tau', 'default')))
    return ' + '.join(parts)

def abl_text(cmd):
    return abl(cmd) + ' (the TD3 reference uses lr 3e-4, tau 0.005, a critic from scratch)'

def lrec_round1(cmd):
    """Round 1 (array 1782771, returns on, L_FB on or off): variants named by the flags that differ from the baseline."""
    if flag(cmd, 'finetune') == 'reward_critic':
        return 'reference: E3 phase 1, 10k labels'
    parts = []
    if flag(cmd, 'rec_fixed_w') == '1': parts.append('fixed readout')
    if flag(cmd, 'rec_bs'): parts.append('minibatch %s' % flag(cmd, 'rec_bs'))
    if flag(cmd, 'lr_coef'): parts.append('B lr x%s' % flag(cmd, 'lr_coef'))
    if flag(cmd, 'b_cosine') == '1': parts.append('cosine')
    if flag(cmd, 'fb_objective') == '0': parts.append('B driven by L_rec only')
    if flag(cmd, 'lam') != '10': parts.append('lam %s' % flag(cmd, 'lam'))
    return 'round 1: ' + (' + '.join(parts) or 'baseline L_rec (lam 10)')


def is_free(cmd):
    """Free round: B driven by L_rec alone (fb_objective=0), no rollouts."""
    return 'fb_continual_temp.py' in cmd and flag(cmd, 'eval_rollouts') == '0'


def free_parts(cmd):
    """Differences of a free-round L_rec run from 'E3-like' (fixed readout, batch 4096, B lr x3 with cosine decay, ortho off)."""
    parts = []
    if flag(cmd, 'rec_fixed_w') != '1':
        parts.append('resolved readout')
        if flag(cmd, 'cross_fit') == '1': parts.append('cross-fit')
        if flag(cmd, 'n_est'): parts.append('n_est %s' % flag(cmd, 'n_est'))
        if flag(cmd, 'ridge'): parts.append('ridge %s' % flag(cmd, 'ridge'))
    bs = flag(cmd, 'rec_bs', '0')
    if bs != '4096': parts.append('whole batch' if bs == '0' else 'batch %s' % bs)
    lr, cos = flag(cmd, 'lr_coef', '1'), flag(cmd, 'b_cosine') == '1'
    if lr != '3' or not cos: parts.append('lr x%s %s' % (lr, 'cosine' if cos else 'constant'))
    if flag(cmd, 'ortho_coef') not in (None, '0'): parts.append('ortho %s' % flag(cmd, 'ortho_coef'))
    return parts


def free_variant(cmd):
    ref = flag(cmd, 'finetune') == 'reward_critic'
    name = 'E3 phase 1' if ref else (', '.join(free_parts(cmd)) or 'E3-like')
    extra = []
    nl = int(flag(cmd, 'n_labeled', '10000'))
    if nl != 10000: extra.append('%sk labels' % (nl // 1000))
    if flag(cmd, 'tasks') != 'run': extra.append(flag(cmd, 'tasks'))
    return name + (' (%s)' % ', '.join(extra) if extra else '')


FREE_PANELS = {      # key = free_parts joined by ', ' (run, 10k labels); value = panels whose line it is
    'resolved readout': ['readout (run, 10k labels)', 'ridge of the resolved readout', 'labels, resolved readout'],
    'resolved readout, cross-fit': ['readout (run, 10k labels)'],
    'resolved readout, n_est 16384': ['readout (run, 10k labels)'],
    'resolved readout, ridge 1e-2': ['ridge of the resolved readout'],
    'resolved readout, ridge 1e-1': ['ridge of the resolved readout'],
    'batch 1024': ['batch size'], 'whole batch': ['batch size'],
    'lr x1 cosine': ['learning rate'], 'lr x1 constant': ['learning rate'], 'lr x3 constant': ['learning rate'], 'lr x10 cosine': ['learning rate'],
    'ortho 0.01': ['ortho term, no L_FB'], 'ortho 0.1': ['ortho term, no L_FB'], 'ortho 1': ['ortho term, no L_FB'],
}
FREE_ORDER = list(FREE_PANELS)
FREE_TASKS = ['run', 'walk', 'stand', 'flip', 'vel8']
HOME = ['readout (run, 10k labels)', 'ridge of the resolved readout', 'batch size', 'learning rate', 'ortho term, no L_FB']   # panels with the E3-like line


def free_class(cmd):
    """(variant, order, panels, series, is_reference) of a free-round run. Panels are separated by '|'; series is the line name in each panel.
    A reference is named '<name of its partner line> (E3 phase 1)', which gives it the color of the partner."""
    ref = flag(cmd, 'finetune') == 'reward_critic'
    nl, task = int(flag(cmd, 'n_labeled', '10000')), flag(cmd, 'tasks')
    parts = [] if ref else free_parts(cmd)
    key, tag = ', '.join(parts), ' (E3 phase 1)' if ref else ''
    memb = []
    if task == 'run' and nl == 10000:
        if ref or not parts:
            memb = [(pn, 'E3 phase 1' if ref else 'E3-like') for pn in HOME]
            memb += [('number of labels', '10k labels' + tag), ('task', 'run' + tag)]
            if ref:
                memb += [(pn, 'E3 phase 1 (reference)' if pn == 'headline' else 'E3 phase 1') for pn in FB_PANELS]
        else:
            memb = [(pn, key) for pn in FREE_PANELS.get(key, [])]
            if key == 'resolved readout':
                memb = [(pn, '10k labels' if pn.startswith('labels') else key) for pn, _ in memb]
    elif not parts or parts == ['resolved readout']:
        base = '%dk labels' % (nl // 1000) if task == 'run' else task
        if parts:
            memb = [('labels, resolved readout', base)]
        else:
            memb = [('number of labels' if task == 'run' else 'task', base + tag)]
    if not memb:
        memb = [('', free_variant(cmd))]
    if task == 'run' and nl == 10000 and not parts:
        order = 0
    elif key in FREE_ORDER:
        order = 1 + FREE_ORDER.index(key)
    else:
        order = 200 + FREE_TASKS.index(task) * 10 if task in FREE_TASKS and task != 'run' else 100 + nl // 1000
    return free_variant(cmd), order, '|'.join(m[0] for m in memb), '|'.join(m[1] for m in memb), ref


def is_fb(cmd):
    """L_FB-on round (array of scripts/a100_dev_lrec_fb.sh): 500k updates, L_FB and ortho active, rollouts on."""
    return 'fb_continual_temp.py' in cmd and flag(cmd, 'steps_per_stage') == '500000' and flag(cmd, 'fb_objective') != '0'


FB_PANELS = ['headline', 'lam sweep', 'ortho_coef at lam 100', 'ortho_coef at lam 10', 'B-only prefit', 'readout and B lr (lam 100)', 'labels and task (lam 100)']


def fb_parts(cmd):
    """(lam, set of modifiers) of an L_FB-on run, relative to 'E3-like L_rec, ortho 1, 10k labels, run'."""
    lam, mods = flag(cmd, 'lam', '1'), []
    if flag(cmd, 'rec_prefit') == '1': mods.append('prefit')
    if flag(cmd, 'ortho_coef') not in (None, '1'): mods.append('ortho ' + flag(cmd, 'ortho_coef'))
    if flag(cmd, 'rec_fixed_w') != '1' and lam != '0': mods.append('resolved readout')
    if flag(cmd, 'lr_coef') == '1' and lam != '0': mods.append('lr x1 cosine')
    if flag(cmd, 'b_cosine') != '1' and flag(cmd, 'rec_fixed_w') == '1': mods.append('lr x3 constant')
    if flag(cmd, 'n_labeled', '10000') != '10000': mods.append('%sk labels' % (int(flag(cmd, 'n_labeled')) // 1000))
    if flag(cmd, 'tasks') != 'run': mods.append(flag(cmd, 'tasks'))
    return lam, mods


def fb_variant(cmd):
    lam, mods = fb_parts(cmd)
    return 'L_FB on: ' + ('lam 0 (control, no L_rec)' if lam == '0' else ', '.join(['lam %s' % lam] + mods))


def fb_class(cmd):
    """(variant, order, panels, series, False). Panels hold at most 5 lines; the default run (lam N, E3-like, ortho 1) is in several."""
    lam, mods = fb_parts(cmd)
    L = int(float(lam))
    m = []                                               # (panel, series)
    if not mods:
        if L > 0: m.append(('lam sweep', 'lam %d' % L))
        if L == 0: m.append(('headline', 'no L_rec (lam 0)'))
        if L == 100:
            m += [('headline', 'lam 100, 10k labels'), ('ortho_coef at lam 100', 'ortho 1'), ('B-only prefit', 'lam 100'),
                  ('readout and B lr (lam 100)', 'fixed readout, lr x3 cosine'), ('labels and task (lam 100)', 'run, 10k labels')]
        if L == 10:
            m += [('ortho_coef at lam 10', 'ortho 1'), ('B-only prefit', 'lam 10')]
    elif mods == ['prefit']:
        m.append(('B-only prefit', 'lam %d + prefit' % L))
    elif len(mods) == 1 and mods[0].startswith('ortho'):
        m.append(('ortho_coef at lam %d' % L, mods[0]))
    elif mods == ['resolved readout']:
        m.append(('readout and B lr (lam 100)', 'resolved readout, lam %d' % L))
        if L == 100: m.append(('headline', 'lam 100, 10k labels, resolved readout'))
    elif mods in (['lr x1 cosine'], ['lr x3 constant']):
        m.append(('readout and B lr (lam 100)', mods[0]))
    elif len(mods) == 1:
        m.append(('labels and task (lam 100)', mods[0]))
        if mods[0] == '100k labels' and L == 100: m.append(('headline', 'lam 100, 100k labels'))
    if not m:
        m = [('', fb_variant(cmd))]
    order = 1 + L // 10 + (0 if not mods else 40 + len(mods[0]))
    return fb_variant(cmd), order, '|'.join(x[0] for x in m), '|'.join(x[1] for x in m), False


def is_ret(cmd):
    """Round 4 (scripts/a100_dev_return.sh): the policy is pointed at the task (z_task_frac), return from fresh labels, stream-only evaluation."""
    return 'fb_continual_temp.py' in cmd and flag(cmd, 'eval_stream_only') == '1'


def ret_parts(cmd):
    lam, ztf, atf = flag(cmd, 'lam', '1'), flag(cmd, 'z_task_frac', '0'), flag(cmd, 'actor_z_task_frac')
    sp = flag(cmd, 'z_task_spread', '0.5')
    ex = []
    if atf not in (None, '-1', ztf): ex.append('actor focus %s' % atf)
    if flag(cmd, 'mix_ratio') == '0': ex.append('no B(s) latents')
    if flag(cmd, 'q_loss_coef'): ex.append('Q loss %s' % flag(cmd, 'q_loss_coef'))
    if flag(cmd, 'fb_objective') == '0': ex.append('Q loss only, no L_FB')
    if flag(cmd, 'rec_prefit') == '1' and flag(cmd, 'freeze_b') == '1': ex.append('prefit, B frozen')
    return lam, ztf, sp, ex


def ret_variant(cmd):
    lam, ztf, sp, ex = ret_parts(cmd)
    return ', '.join(['lam %s' % lam, 'focus %s' % ztf] + (['noise %s' % sp] if ztf != '0' or ex else []) + ex)


def ret_class(cmd):
    """(variant, order, panels, series, False). A panel holds at most 5 lines; the base run (lam 100, focus 1, noise 0.2) is in all of them."""
    lam, ztf, sp, ex = ret_parts(cmd)
    L, base = float(lam), (float(lam) == 100 and ztf == '1.0' and sp == '0.2' and not ex)
    m = []
    if not ex and L == 100 and (sp == '0.2' or ztf == '0'):
        name = {'0': 'uniform z (no focus)', '0.5': 'focus 0.5', '0.8': 'focus 0.8', '1.0': 'focus 1.0'}.get(ztf)
        if name: m.append(('task focus', name))
    if not ex and L == 0 and ztf == '0.5': m.append(('task focus', 'focus 0.5, no L_rec'))
    if not ex and L == 100 and ztf == '1.0': m.append(('noise around the latent', 'noise %s' % sp))
    if base:
        m += [('who sees the task latent', 'F and actor, focus 1.0'), ('is L_rec needed', 'lam 100'), ('critic objective', 'default (L_FB + Q loss 0.01)')]
    if not ex and L == 100 and ztf == '0.5' and sp == '0.2': m.append(('who sees the task latent', 'F and actor, focus 0.5'))
    if ex == ['actor focus 1.0'] and L == 100:
        m.append(('who sees the task latent', 'actor only, F half-focused' if ztf == '0.5' else 'actor only, F uniform'))
    if ex == ['no B(s) latents']: m.append(('who sees the task latent', 'F without B(s) latents'))
    if not ex and ztf == '1.0' and sp == '0.2' and L in (0, 30, 300): m.append(('is L_rec needed', 'lam %d%s' % (L, ' (no L_rec)' if L == 0 else '')))
    if ex and ex[0] in ('Q loss 0.1', 'Q loss 1.0'): m.append(('critic objective', ex[0]))
    if ex == ['Q loss only, no L_FB']: m.append(('critic objective', 'Q loss only (no L_FB)'))
    if ex == ['prefit, B frozen']: m.append(('critic objective', 'B-only prefit, then B frozen'))
    if not m: m = [('', ret_variant(cmd))]
    order = 1 + int(L // 10) + int(float(ztf) * 10) + 40 * len(ex)
    return ret_variant(cmd), order, '|'.join(x[0] for x in m), '|'.join(x[1] for x in m), False


def lrec_class(cmd):
    """(variant, order, panel, series, is_reference) for fb_continual_temp.py runs."""
    if is_ret(cmd):
        return ret_class(cmd)
    if is_fb(cmd):
        return fb_class(cmd)
    if is_free(cmd):
        return free_class(cmd)
    v = lrec_round1(cmd)
    R1A, R1B = 'round 1: single changes', 'round 1: combined changes'
    if v.startswith('reference'):
        return v, 0, R1A + '|' + R1B, 'E3 phase 1|E3 phase 1', True
    single = ('baseline', 'lam 100', 'fixed readout', 'minibatch 4096', 'B lr x3 + cosine')
    name = v[len('round 1: '):]
    if name.startswith('baseline'):
        return v, 1, R1A + '|' + R1B, 'baseline|baseline', False
    return v, 2 + len(name), R1A if name in single else R1B, name, False

FINAL_TASKS = ['stand', 'run', 'flip', 'supine', 'jump_any', 'kick_l', 'split', 'flamingo_r']


def is_final(cmd):
    """Experiments of the final task list (tools/queue_final.py): B-only learnability, TD3 on the true reward, fine-tuning with bench=final, evaluations."""
    return ('tools/b_only_fit.py' in cmd or flag(cmd, 'bench') == 'final'
            or ('offline_rl_approx.py' in cmd and flag(cmd, 'reward_approx') in (None, 'true') and flag(cmd, 'task') in FINAL_TASKS))


def final_kind(cmd):
    if 'tools/b_only_fit.py' in cmd: return 'bonly'
    if 'offline_rl_approx.py' in cmd: return 'td3'
    if flag(cmd, 'eval_ckpt'): return 'eval'
    return 'ft'


def final_text(cmd):
    k, t = final_kind(cmd), (flag(cmd, 'task') or flag(cmd, 'tasks') or '')
    if k == 'bonly':
        return ('B-only learnability of the 8 tasks',
                'B alone is fitted from the pretrained B on the reward of each of the 8 tasks (fixed readout, 30k steps, 10k and 100k labelled states) and the held-out reward error is measured before and after. Nothing else is trained.')
    if k == 'td3':
        return ('TD3 upper bound: %s' % t, 'Offline TD3 from scratch on the TRUE reward of %s (no FB model, no latent), 1M updates, evaluated on the same reward: what a single-task policy reaches on this dataset.' % t)
    if k == 'eval':
        src = flag(cmd, 'eval_ckpt')
        who = 'the pretrained model' if 'FBpretrain' in src else ('the model fine-tuned on %s' % t if 'final8' in src else 'the run model (array 1788307)')
        return ('Evaluation on the 8 tasks: %s' % who, 'No training. Zero-shot return of %s on each of the 8 tasks (latent inferred from 10k labelled states, 20 episodes).' % who)
    return ('Fine-tune on %s (best setup)' % t,
            'The best setup so far (lam 100, focus 0.5, noise 0.2, actor focus 1.0; 500k updates, 100k labelled states, no retention terms) trained on %s alone. The return on %s is evaluated every 10k updates; a final evaluation on all 8 tasks follows.' % (t, t))


def final_class(cmd):
    k, t = final_kind(cmd), (flag(cmd, 'task') or flag(cmd, 'tasks') or '')
    v = {'bonly': 'B-only learnability', 'td3': 'TD3 upper bound, %s' % t, 'ft': 'Fine-tuned on %s' % t,
         'eval': 'Evaluation, ' + ('pretrained model' if 'FBpretrain' in (flag(cmd, 'eval_ckpt') or '') else 'model of %s' % t)}[k]
    order = {'bonly': 0, 'td3': 10, 'ft': 30, 'eval': 60}[k] + (FINAL_TASKS.index(t) if t in FINAL_TASKS else 0)
    return 'final-tasks', v, order, '', v, False


def rw_is(cmd):
    """Retention experiments (tools/queue_retention.py): bench=final with mu_b or mu_q > 0, or an evaluation of a models/ret/<name> checkpoint."""
    if 'fb_continual_temp.py' not in cmd or flag(cmd, 'bench') != 'final':
        return False
    return (flag(cmd, 'mu_b', '0') not in ('0', '0.0') or flag(cmd, 'mu_q', '0') not in ('0', '0.0') or 'models/ret/' in (flag(cmd, 'eval_ckpt') or ''))


def rw_name(cmd):
    m = re.search(r'models/ret/([^/\s]+)', cmd)
    return m.group(1) if m else ''


def rw_var(cmd):
    """Variant label: actor_z_task_frac (share of actor updates on the run latent; 1.0 = the best setup), mu_b, mu_q."""
    return 'actor %s, mu_b %s, mu_q %s' % (flag(cmd, 'actor_z_task_frac', '1.0'), flag(cmd, 'mu_b'), flag(cmd, 'mu_q'))


def rw_text(cmd):
    if flag(cmd, 'eval_ckpt'):
        return ('Retention: evaluation of %s on the 8 tasks' % rw_name(cmd), 'No training. Zero-shot return and reward error of the model %s on each of the 8 tasks.' % rw_name(cmd))
    return ('Retention: best setup on run, %s' % rw_var(cmd),
            'The best setup of the return study (lam 100, focus 0.5, noise 0.2, actor focus %s; 500k updates, 100k labelled states) fine-tuned on run WITH the retention terms mu_b=%s (loss of the span of B for the pretrained family of rewards) and mu_q=%s (change of the values of that family). Question: do the other tasks keep their performance while run is learned?' % (flag(cmd, 'actor_z_task_frac', '1.0'), flag(cmd, 'mu_b'), flag(cmd, 'mu_q')))


def rw_class(cmd):
    ev = bool(flag(cmd, 'eval_ckpt'))
    v = ('Evaluation, ' + rw_name(cmd)) if ev else rw_var(cmd)
    try:
        order = float(flag(cmd, 'mu_b', '0')) + 0.001 * float(flag(cmd, 'mu_q', '0')) + 10000 * (1 - float(flag(cmd, 'actor_z_task_frac', '1.0'))) + (100000 if ev else 0)
    except ValueError:
        order = 0
    return 'retention', v, order, '', v, False


def ep_is(cmd):
    """Fast eps-only retention study (tools/queue_eps.py): models/eps/<config>_r<k>."""
    return 'fb_continual_temp.py' in cmd and 'models/eps/' in cmd


def ep_parts(cmd):
    m = re.search(r'models/eps/(\S+?)_r(\d+)\b', cmd)
    mb, mq = flag(cmd, 'mu_b', '0'), flag(cmd, 'mu_q', '0')
    z = lambda v: float(v) == 0
    lab = 'no retention terms' if z(mb) and z(mq) else ('mu_q %s' % mq if z(mb) else ('mu_b %s' % mb if z(mq) else 'mu_b %s, mu_q %s' % (mb, mq)))
    if flag(cmd, 'ridge') not in (None, '0', '0.0'): lab += ', ridge %s' % flag(cmd, 'ridge')
    if flag(cmd, 'alpha'): lab += ', alpha %s' % flag(cmd, 'alpha')
    return (flag(cmd, 'tasks') or '', mb, mq, lab, m.group(2) if m else '1')


def ep_text(cmd):
    task, mb, mq, lab, k = ep_parts(cmd)
    if ',' in task:
        return ('Eps study: stream %s, %s (repeat %s)' % (' > '.join(task.split(',')), lab, k),
                'Stream of %d tasks, one stage of 30k updates each (%s), on the pretrained walker FB model, with mu_b=%s, mu_q=%s (est_same=1, ridge=0, no rollouts). '
                'After each stage the reward error eps of the 8 tasks is evaluated (fresh readout, and the stored latent carried through the stages for the tasks already learned): '
                'the tasks of earlier stages should keep their eps while the later ones are learned.' % (len(task.split(',')), ' > '.join(task.split(',')), mb, mq))
    return ('Eps study: fine-tune on %s, %s (repeat %s)' % (task, lab, k),
            'Fast retention study, eps only: the pretrained walker FB model is fine-tuned on %s for 30k updates (100k labelled states, lam 100, fixed readout, minibatch 4096, B lr x3 with cosine decay, '
            'focus 0.5, noise 0.2; est_same=1, ridge=0), mu_b=%s, mu_q=%s, with no rollouts. The reward error eps of the 8 tasks is evaluated at 0, 10k, 20k and 30k updates: '
            'eps of %s should fall and eps of the other tasks should stay at the pretrained level.' % (task, mb, mq, task))


EP_MQ_SMALL, EP_MQ_LARGE, EP_MB, EP_BOTH = 'mu_q alone, 0.01 to 0.5', 'mu_q alone, 1 to 10', 'mu_b alone', 'mu_b and mu_q together'


def ep_class(cmd):
    task, mb, mq, lab, k = ep_parts(cmd)
    b, q = float(mb), float(mq)
    order = b / 1e5 + q
    if ',' in task:       # a stream: shown in the stream table, not in the charts
        sk = 's1' if task.startswith('run,') else ('s8' if task.count(',') == 7 else 's2')
        return 'eps-study', 'stream %s: %s' % (sk, lab), 1000 + order, '', '', False
    if task != 'run':
        pn = 'fine-tuning on %s' % task
        return 'eps-study', '%s: %s' % (task, lab), order, pn, lab, False
    panels = []
    if b == 0 and q == 0:
        panels = [EP_MQ_SMALL, EP_MQ_LARGE, EP_MB, EP_BOTH]
    elif b == 0:
        panels = [EP_MQ_SMALL if q <= 0.5 else EP_MQ_LARGE]
    elif q == 0:
        panels = [EP_MB]
    elif not (b == 1000 and q in (0.01, 0.1)):         # a panel holds at most 5 lines; the (1000, 0.01) and (1000, 0.1) runs stay in the table
        panels = [EP_BOTH]
    return 'eps-study', 'run: %s' % lab, order, '|'.join(panels), '|'.join([lab] * len(panels)), False


def sn_is(cmd):
    """Sanity runs of mu_b / mu_q (tools/queue_sanity.py): models/ret/san*, lam=0, uniform latents."""
    return 'fb_continual_temp.py' in cmd and 'models/ret/san' in cmd


def sn_name(cmd):
    m = re.search(r'models/ret/(san[^/\s]+)', cmd)
    return m.group(1) if m else ''


def sn_parts(cmd):
    """(group, loss, mu_b, mu_q, same, steps, lr_note)"""
    fbo, ql = flag(cmd, 'fb_objective', '1'), flag(cmd, 'q_loss', '1')
    grp = 'act' if flag(cmd, 'freeze_fb') == '1' else ('C' if ql == '0' else ('B' if fbo == '0' else 'A'))
    loss = {'act': 'actor only (F and B frozen)', 'C': 'only mu_b R^B and mu_q R^Q train F and B',
            'B': 'Q loss + ortho (L_FB off)', 'A': 'pretraining loss (L_FB + Q loss + ortho)'}[grp]
    steps = int(flag(cmd, 'steps_per_stage', '200000'))
    lr = 'lr/3' if flag(cmd, 'lr') == '0.00003' else ''
    return grp, loss, flag(cmd, 'mu_b', '0'), flag(cmd, 'mu_q', '0'), flag(cmd, 'est_same') == '1', steps, lr


def sn_var(cmd):
    grp, loss, mb, mq, same, steps, lr = sn_parts(cmd)
    return '%s, mu_b %s, mu_q %s%s%s%s' % (loss, mb, mq, ', Sigma_old on the same states' if same else '',
                                           ', %dk updates' % (steps // 1000) if steps != 200000 else '', ', ' + lr if lr else '')


def sn_text(cmd):
    if flag(cmd, 'eval_ckpt'):
        return ('Sanity: evaluation of %s on the 8 tasks' % sn_name(cmd), 'No training. Zero-shot return and reward error of the model %s on each of the 8 tasks.' % sn_name(cmd))
    return ('Sanity (lam 0): %s' % sn_var(cmd),
            'Sanity check of the retention terms: the pretrained walker FB model is trained on run with lam=0 (no reward term), ridge=0 and uniform latents everywhere (z_task_frac=0, actor_z_task_frac=0), so the model starts at theta_old and nothing asks it to learn run. '
            'Loss on F and B: %s; mu_b=%s, mu_q=%s%s; %d updates%s. The model should stay where it is; compare with the pretrained model on the 8 tasks (an evaluation follows in the same job).'
            % (sn_parts(cmd)[1], sn_parts(cmd)[2], sn_parts(cmd)[3],
               '; Sigma_old re-estimated on the states of the step (est_same=1)' if sn_parts(cmd)[4] else '', sn_parts(cmd)[5], ', lr/3' if sn_parts(cmd)[6] else ''))


def sn_class(cmd):
    """(family, variant, order, panels, series, ref). A panel holds at most 5 lines."""
    if flag(cmd, 'eval_ckpt'):
        n = sn_name(cmd) if sn_name(cmd) else re.search(r'models/ret/([^/\s]+)', cmd).group(1)
        return 'sanity', 'Evaluation, ' + n, 100000, '', 'Evaluation, ' + n, False
    grp, loss, mb, mq, same, steps, lr = sn_parts(cmd)
    mu = 'mu_b %s, mu_q %s' % (mb, mq)
    ctl = grp == 'A' and mb == '0' and mq == '0' and steps == 200000 and not lr
    panels, series = [], []
    if grp == 'A' and steps == 200000 and not lr and not same:
        panels.append('pretraining loss on'); series.append(mu)
    if grp == 'A' and steps == 200000 and not lr and (same or ctl):
        panels.append('pretraining loss on, Sigma_old on the same states'); series.append(mu + ('' if ctl or not same else ' (same states)'))
    if grp == 'B':
        panels.append('L_FB off (Q loss + ortho)'); series.append(mu + (' (same states)' if same else ''))
    if grp == 'C':
        panels.append('only mu_b and mu_q train F and B'); series.append(mu + (' (same states)' if same else ''))
    if grp == 'A' and mb == '0' and mq == '0':
        panels.append('drift without retention terms'); series.append('pretraining loss, %dk updates%s' % (steps // 1000, ', ' + lr if lr else ''))
    if grp == 'act' or ctl:
        panels.append('actor only (F and B frozen)'); series.append('actor only, %dk updates' % (steps // 1000) if grp == 'act' else 'pretraining loss (F and B trained)')
    order = {'A': 0, 'B': 100, 'C': 200, 'act': 300}[grp] + float(mb) / 1000 + float(mq) + (0.5 if same else 0) + steps / 1e7
    return 'sanity', sn_var(cmd), order, '|'.join(panels), '|'.join(series), False


def describe(j):
    cmd, st = j['command'] or '', j['status']
    arr = j['arrayJob'] or j['jobId']
    tail = ''
    if ep_is(cmd):
        title, desc = ep_text(cmd)
    elif sn_is(cmd):
        title, desc = sn_text(cmd)
    elif rw_is(cmd):
        title, desc = rw_text(cmd)
    elif is_final(cmd):
        title, desc = final_text(cmd)
    elif 'fb_continual_temp.py' in cmd:
        v = ret_variant(cmd) if is_ret(cmd) else (fb_variant(cmd) if is_fb(cmd) else (free_variant(cmd) if is_free(cmd) else lrec_round1(cmd)))
        title = ('Return with task focus: %s' if is_ret(cmd) else 'L_rec vs E3 phase 1: %s') % v
        desc = ('Which differences between L_rec (continual) and fit_backward_to_reward (E3 phase 1) make B regress onto the reward as well? '
                'Run of fb_continual_temp.py on walker %s, %s labeled states, variant: %s. ' % (flag(cmd, 'tasks'), flag(cmd, 'n_labeled'), v))
        if is_ret(cmd):
            desc += ('The policy is pointed at the task: %s of the z of L_FB and of the actor loss are the current task latent (angular noise %s), the rest uniform. '
                     'Return = zero-shot with the latent inferred from fresh labels, every 10k updates, 20 episodes. L_FB and ortho on, lam %s, E3-like L_rec, %s updates.'
                     % (flag(cmd, 'z_task_frac', '0'), flag(cmd, 'z_task_spread', '0.5'), flag(cmd, 'lam'), flag(cmd, 'steps_per_stage')))
        elif is_fb(cmd):
            desc += ('L_FB and the ortho term are active, %s updates, F and the actor on uniform z, returns evaluated every 25k updates. Question: how low can the held-out '
                     'eps go while L_FB and ortho stay active, and at what price in orth_l2, fb_loss and return? E3-like L_rec = fixed readout, batch 4096, B lr x3 with cosine decay.'
                     % flag(cmd, 'steps_per_stage'))
        elif is_free(cmd):
            desc += ('B is driven by L_rec alone (fb_objective=0, no L_FB), %s updates, no rollouts. E3-like = fixed readout, batch 4096, B lr x3 with cosine '
                     'decay, ortho_coef=0; the reference is fit_backward_to_reward itself (30k B-only steps). Metric: held-out eps (eval_log.csv, %s_fresh_eps).'
                     % (flag(cmd, 'steps_per_stage'), flag(cmd, 'tasks')))
        else:
            desc += 'Single stage of %s updates, mu_b=mu_q=0. Metric: held-out eps and correlation of the reward reconstruction.' % flag(cmd, 'steps_per_stage')
    elif 'fb_critic_oracle.py' in cmd:
        real = flag(cmd, 'q_true_reward')
        what = 'true task reward' if real == '1' else 'implicit reward B Sigma^-1 z'
        seed = [t for t in cmd.split() if t.startswith('seed=')][-1].split('=')[1]
        title = 'Critic oracle, %s' % what + ('' if seed == '$s' else ', seed %s' % seed)
        desc = ('Diagnostic upper bound on walker run. B is pretrained and frozen; F and the actor are fine-tuned on one task '
                'with the task latent as the only z and the Q loss only (no FB objective, no orthonormality, no continual terms). '
                'The TD target uses the %s. 200k steps.' % ('TRUE reward of every dataset state (oracle)' if real == '1' else 'implicit reward of the original auxiliary loss (version 1)'))
        if seed == '$s':
            tail = ' Failed at start: the launch loop left seed empty (seed=$s), so the script stopped while parsing arguments; relaunched as job 1725616.'
    elif 'fb_continual.py' in cmd and flag(cmd, 'freeze_b') == '1':
        spread = flag(cmd, 'z_task_spread')
        title = 'Frozen B, task latent, spread %s' % spread
        desc = ('Diagnostic on walker run (500k steps, ortho_coef=0, lam=mu_b=mu_q=0, so the continual terms are off). B is frozen; F and the actor '
                'train with z equal to the current task latent (z_task_frac=1) plus angular noise of %s (0 = exactly the latent). '
                'Question: how well does the policy do when B and the task latent are fixed and only F and the actor adapt?' % spread)
    elif 'offline_rl_approx.py' in cmd and flag(cmd, 'reward_approx') in ('true', 'lrec_detach', 'lrec_full', 'fixed_z', 'mlp'):
        ra, an, nt = flag(cmd, 'reward_approx'), flag(cmd, 'approx_n'), flag(cmd, 'n_transitions')
        title = 'Single-reward TD3, reward = %s%s' % (ra, ', approx_n %s' % an if an else '')
        desc = ('Single-reward offline TD3 baseline on walker walk (no FB), trained on a learned approximation of the reward instead of the true one: '
                'reward_approx=%s%s. Evaluation is always on the true reward, so the curves compare with reward_approx=true.' % (ra, '' if not an else ' fit on %s dataset states' % an))
        if nt:
            desc += ' Dataset subsampled to %s transitions.' % nt
        if arr in ('1741653', '1741821'):
            tail = ' Cancelled after about 6 minutes; resubmitted with n_transitions=100000 and approx_n=10000 (jobs 1742199 and following).'
        if arr in ('1742199',) or j['jobId'] in ('1742345', '1742346', '1742368', '1742199'):
            tail = ' Stopped by the 15 minute time limit.'
    elif 'offline_rl_approx.py' in cmd:
        ra, an, task = flag(cmd, 'reward_approx'), flag(cmd, 'approx_n'), flag(cmd, 'task')
        ref = 'R1' if ra == 'fb_pretrained' else 'R2'
        title = 'TD3 reference %s (%s), %s labeled states, %s' % (ref, ra, an, task)
        desc = ('Single-reward TD3 from scratch on walker %s with the reward of the fine-tuning options. '
                '%s: reward = B^T w from the pretrained FB (w = Sigma^-1 z); this is the reward that finetune=critic trains on. '
                % (task, 'R1' if ref == 'R1' else 'R2')
                ) if ref == 'R1' else (
                'Single-reward TD3 from scratch on walker %s. R2: same B and w, then B regressed with w fixed (warm-started fixed-z experiment); '
                'this is the reward that finetune=reward_critic trains on.' % task)
        desc += ' Label budget: %s states.' % an
    else:
        ft, nl, task = flag(cmd, 'finetune'), flag(cmd, 'n_labeled'), flag(cmd, 'tasks')
        names = {'actor': ('E1', 'F and B frozen, only the actor is trained'),
                 'critic': ('E2', 'B frozen; F trained with the Q loss only on reward B^T w_q (w_q = Sigma_old^-1 z); actor trained'),
                 'reward_critic': ('E3', 'first B is regressed alone on the labeled set with the readout fixed, then same as E2 with the new B')}
        e, how = names[ft]
        title = 'Fine-tune FB, %s (%s), %s labeled states, %s' % (ft, e, nl, task)
        desc = ('Single-task adaptation of a pretrained FB on walker %s, 1M steps: %s.' % (task, how))
        if abl(cmd):
            title = 'E3 ablation, %s, %s labeled states' % (abl(cmd), nl)
            desc = ('Why is R2 (TD3 from scratch on the fine-tuned-B reward) better than E3? Same as E3 (finetune=reward_critic, walker %s, 1M steps) '
                    'but with: %s. Control: the E3 runs of the finetune family.' % (task, abl_text(cmd)))
        if arr == '1744529':
            tail = ' Cancelled after about 2 minutes; this submission used task=walk and was resubmitted on task=run as job 1744592.'
    if arr == '1744529' and 'offline_rl_approx.py' in cmd:
        tail = ' Cancelled after about 2 minutes; this submission used task=walk and was resubmitted on task=run as job 1744592.'
    desc += ' Checkpoint: ' + CK + '.' if 'checkpoint=' in cmd else ''
    return title, (desc + tail).strip()

FAMILIES = {
    'frozen-b': ('Frozen B with the task latent', 1,
                 'Does freezing B and training F and the actor on the task latent improve the return? Walker run, 500k updates.'),
    'oracle': ('Critic oracle (upper bound)', 2,
               'How much can the critic gain from knowing the true reward? B frozen, Q loss only, walker run, 200k updates.'),
    'finetune': ('Fine-tuning FB vs TD3 references', 3,
                 'How should a pretrained FB be adapted to one reward with few labels? E1 trains the actor only, E2 the critic with B frozen, E3 first fits B to the reward; R1 and R2 are TD3 from scratch on the same two rewards. Walker run, 1M updates.'),
    'finetune-ablation': ('E3 ablation: warm start, lr, tau', 5,
                          'Why does E3 end below its TD3 reference R2 although both train on the same fitted reward? Walker run, 10k labels, 1M updates.'),
    'return-focus': ('Return with the policy pointed at the task', 0,
                     "Can the return reach the E3 level (419-438 after 1M updates; TD3 on the same reward 475-485) when F and the actor train partly on the task latent, with L_rec, L_FB and the orthonormality term all active? Walker run, 100k labels, 500k updates."),
    'lrec-vs-fit': ('L_rec vs fit_backward_to_reward', 0.5,
                    "Can L_rec, the reward term of the continual method, fit the reward in B as well as the E3 reference (fit_backward_to_reward) while L_FB and the orthonormality term stay active? Walker run, one stage."),
    'eps-study': ('Fast retention study: reward error eps only', -2,
                  'Fine-tune on one task for 30k updates and look at the reward error eps of all 8 tasks: eps of the trained task should fall, the eps of the other tasks should stay at the pretrained level. Which values of mu_b and mu_q do that?'),
    'sanity': ('Sanity check of mu_b and mu_q', 0.06,
                'Do the retention terms leave a model alone when theta_new = theta_old? lam=0, uniform latents, nothing asks the model to learn run. Walker, 200k updates, 26 runs in 3 waves.'),
    'td3-cross': ('Optimal policies of each task, evaluated on every task', -0.9,
        'If the optimal policy of task i is scored with the reward of task j, how much does it earn? A diagonal matrix means the tasks are distinct, so a gain on another task during fine-tuning is real learning, not a side effect of the behaviour.'),
    'task-design': ('Reward design: tasks that are not aligned with the built-in ones', -1,
                    'Which new walker rewards are uncorrelated with stand, walk, vel8, run and flip, and with each other? 54 rewards (48 new, 6 from the first study) defined on the observation, evaluated on 100k dataset states, no training of anything.'),
    'retention': ('Retention: fine-tune on run without forgetting the other tasks', 0.05,
                  'Can the retention terms mu_b and mu_q keep the performance of the other tasks while the best setup is fine-tuned on run? Reference: the same setup without them (FB_run).'),
    'final-tasks': ('Task list: learnability, upper bound, fine-tuning', 0.2,
                    'For the selected task list (stand, run, flip, supine, jump_any, kick_l, split, flamingo_r): can B encode each task, what does TD3 reach on the true reward, and what happens to the other tasks when the best setup is fine-tuned on one of them?'),
    'td3-learned': ('Single-reward TD3 with learned rewards', 4,
                    'Walker walk. Offline TD3 on an approximation of the reward (lrec_detach, lrec_full, fixed_z, mlp) instead of the true one; evaluation on the true reward.'),
}

# what each family concludes and the figures that show it (a figure = one metric of one panel, with the reason to look at it)
SETUP = {
    'eps-study': 'Start: the pretrained walker FB model (reward error eps of run 0.351, of the 5 unaligned tasks 0.35 to 0.78). Every run fine-tunes it on ONE task for 30k updates with the best setup of the return study (100k labelled states, reward term L_rec with weight 100 and a fixed readout on minibatches of 4096, B learning rate x3 with cosine decay, the task latent in half of the latents of L_FB and of the actor) plus the retention terms mu_b (R^B, the span of B) and mu_q (R^Q, the values of the old family), with Sigma_old re-estimated on the states of the step (est_same=1) and ridge=0. No rollouts: only eps, the share of the reward energy that B cannot explain on held-out states (latent fitted on fresh labels), for the 8 tasks of the list, at 0, 10k, 20k and 30k updates. Each chart has three panels side by side: the task fine-tuned on, the tasks that share its span (for run: stand and flip), and all the others, averaged. A line is the mean of the runs of one setting (2 or 3 seeds, band = standard deviation). Goal: the left chart falls, the other two do not rise.',
    'sanity': 'Start: the pretrained walker FB model. Every run trains it on the task run for 200k updates (100k labelled states of run, 10k per evaluation) with lam=0 (no reward term), ridge=0, and uniform latents for F and the actor (z_task_frac=0, actor_z_task_frac=0), so the model begins at theta_old and nothing asks it to learn run. Groups: A = the pretraining loss (L_FB + Q loss + ortho) with mu_b and mu_q varied; B = fb_objective=0 (Q loss + ortho, L_FB off); C = fb_objective=0 q_loss=0 ortho_coef=0 (only mu_b R^B + mu_q R^Q trains F and B); actor only = freeze_fb=1; est_same=1 = Sigma_old re-estimated on the states of the step instead of on 50000 others; the rest are controls with fewer updates or a lower learning rate. Charts: the reward error of B on run along the training (lower is better; the pretrained model is at 0.33) and the orthonormality error. After training every model is evaluated zero-shot on the 8 tasks (latent from 10k labelled states, 20 episodes): tools/retention_report.py, docs/sanity_plan.md.',
    'retention': 'Start: the pretrained walker FB model. Every run fine-tunes it on the task run for 500k updates with the best setup of the return study (reward term L_rec lam 100 on 100k labelled states, focus 0.5, noise 0.2, actor focus 1.0 unless the variant says otherwise: "actor x" = share of actor updates on the run latent, the rest on uniform latents; L_FB and orthonormality on) plus the retention terms: mu_b = the loss of the span of B (the share of reward energy of the old family of rewards that B can no longer represent), mu_q = the change of the values (F^T z) of that family. With one task and no stored latents the old family is every reward in the span of the pretrained B (latents drawn uniformly on the sphere). Then each model is evaluated zero-shot on the 8 tasks of the list (latent inferred from 10k labelled states, 20 episodes) and compared with the pretrained model and with FB_run (no retention). Target: run return >= 0.9 x FB_run, the tasks the pretrained model does well (>= 300) keep >= 85% of their return, reward error of the unaligned tasks within +0.03.',
    'final-tasks': 'B-only learnability: B alone is fitted from the pretrained B on each task (fixed readout, 30k steps) and the held-out reward error is measured. TD3 upper bound: offline TD3 from scratch on the true reward of each task, 1M updates, one run. Fine-tuning: the best setup of the return study (lam 100, focus 0.5, noise 0.2, actor focus 1.0; 500k updates, 100k labelled states, no retention terms) trained on one task at a time, the return on that task evaluated during training, then every model evaluated zero-shot on all 8 tasks (latent inferred from 10k labelled states, 20 episodes). Experiments are submitted automatically from a local queue (tools/queue.py).',
    'return-focus': 'All fine-tuned models start from the same pretrained FB model (the "pretrained model" row of the tables). Each is trained for 500k updates on one task, run, with 100k labelled states of run: B, F and the actor are all updated (the FB objective, the orthonormality term, and the reward term L_rec that regresses the reward of run on B). In addition the latent of run is mixed into the latents used to train F and the actor (focus). The retention terms are off: there is only one task. Evaluation: zero-shot return, the latent being inferred from 10k labelled states of the task, 20 episodes of 1000 steps.',
    'lrec-vs-fit': 'One stage on the task run, from the pretrained walker model. The reference (dashed, "E3 phase 1") is B alone regressed on the reward with a fixed readout for 30k steps. L_rec is the reward term of the continual method that does the same regression inside the joint training with L_FB and the orthonormality term. eps is the reward reconstruction error on held-out states (lower is better; 1 means nothing is explained). In the run names: lam = weight of L_rec, ortho = coefficient of the orthonormality term, prefit = a B-only fit before the joint training, resolved readout = the readout is re-solved from B at every step (the current method; otherwise fixed), labels = labelled states (10k unless stated).',
    'frozen-b': 'Pretrained walker FB model, B and the task latent frozen; only F and the actor are trained, for 500k updates on the task run, with every training latent equal to the latent of run plus angular noise (spread: 0 = exactly the latent, 0.2 = a small cone around it). Return = zero-shot return on run, 20 episodes. 3 runs per setting.',
    'oracle': 'Pretrained walker FB model, B frozen; F and the actor are trained for 200k updates on the task run with the run latent as the only latent and the Q loss only (no FB objective). The critic reward is either the true reward of every dataset state (oracle) or the implicit reward B(s)^T Sigma^-1 z of FB. 2 runs each.',
    'finetune': 'Walker task run, 1M updates, from the pretrained FB model. E1: only the actor is trained (F and B frozen). E2: B frozen, F trained with the Q loss on the reward implied by B. E3: B is first regressed on the reward of run (30k steps), then as E2. R1 and R2: single-reward TD3 from scratch (no FB) on the reward E2 and E3 train on. 10k or 100k labelled states, 1 run each.',
    'finetune-ablation': 'E3 of the Fine-tuning family (B regressed on the reward, then the critic trained, 1M updates, 10k labels) with changes: "F and actor re-initialised" starts F and the actor from scratch (B kept); "lr 3e-4, tau 0.005" uses the learning rate and target rate of the TD3 reference instead of the FB ones (1e-4, 0.01). 2 runs per variant.',
}


def ep_figures():
    rows = [(EP_MQ_SMALL, 'run, mu_q alone (0.01 to 0.5)', 'run'), (EP_MQ_LARGE, 'run, mu_q alone (1 to 10)', 'run'), (EP_MB, 'run, mu_b alone', 'run'), (EP_BOTH, 'run, mu_b and mu_q together', 'run')]
    rows += [('fine-tuning on %s' % t, 'fine-tuning on %s' % t, t) for t in ('supine', 'split', 'jump_any', 'flamingo_r', 'stand', 'flip', 'kick_l')]
    figs = []
    for panel, name, task in rows:
        if task == 'run':
            a = ('%s: run (the task fine-tuned on)' % name, 'Does the trained task still get encoded? Lower is better; without retention terms run falls from 0.35 to 0.04 within 10k updates.')
            b = ('%s: stand and flip (mean)' % name, 'The two tasks that share their span with run: they may fall too, they must not rise.')
            c = ('%s: the 5 other tasks (mean)' % name, 'supine, jump_any, kick_l, split, flamingo_r: the tasks that should stay at the pretrained level (0.54 averaged), flat or lower is good.')
        else:
            a = ('%s: %s (trained)' % (name, task), 'Does the trained task still get encoded? Lower is better.')
            al = [x for x in ('run', 'stand', 'flip') if x != task]
            b = ('%s: %s (mean)' % (name, ' and '.join(al) if len(al) == 2 else 'run, stand and flip'),
                 'The tasks that share a span with it; they must not rise.')
            c = ('%s: the %d other tasks (mean)' % (name, 5 if task in ('stand', 'flip') else 4), 'The tasks that should stay at the pretrained level, flat or lower is good.')
        for plot, (t, w) in zip(('epsA', 'epsB', 'epsC'), (a, b, c)):
            figs.append({'plot': plot, 'panel': panel, 'title': t, 'why': w})
    figs.append({'type': 'streams', 'title': 'Streams of 4 tasks: do the earlier tasks keep their eps?',
                 'why': 'Each stream trains four tasks one after the other (30k updates each); a retention setting should keep the eps of the tasks learned earlier (underlined) low and leave the others where they were.'})
    return figs


EXTRA = {
    'eps-study': {
        'cols': 3, 'table': 'eps',
        'summary': 'One task fine-tuned for 30k updates (charts, one row per setting): eps of the task falls from 0.3-0.8 to 0.03-0.08 within 10k updates, and without retention terms the eps of the other tasks RISES (+0.08 to +0.16 on run, stand, flip, jump_any, kick_l, flamingo_r). mu_q is the term that stops it: mu_q 0.5 alone, or with mu_b 100, keeps every other task flat or lower on all 8 tasks (3 seeds, others -0.05 to +0.00) for +0.01 to +0.02 of eps on the trained task; mu_q 0.3 is too weak, mu_q >= 2 blocks the fit, mu_b alone does not help. Streams of four tasks (table at the end): with the default alpha 0.5 a task learned earlier is forgotten (run: 0.04 after its stage, 0.35 after the fourth, the pretrained level) and the stored latents explode (eps up to 1e10); with alpha 0.99 (the retention terms look almost only at the stored task latents) plus mu_b and mu_q 0.5 the earlier tasks keep their eps and the stored latents stay valid (eps <= 0.19). Stream s1 after four stages, alpha 0.99 + mu_b 100: run 0.082, jump_any 0.074, flamingo_r 0.090, supine 0.037 (pretrained 0.34 / 0.41 / 0.78 / 0.34). A stream of all 8 tasks (supine, kick_l, flamingo_r, split, jump_any, stand, run, flip): without retention terms nothing of the earlier tasks is left at the end (0.43-0.79, the pretrained level); mu_b 100 keeps about half (supine 0.23, kick_l 0.35, flamingo_r 0.35, split 0.26, jump_any 0.26); mu_b 300 keeps most of it (0.13, 0.10, 0.15, 0.13, 0.09 against 0.03-0.06 right after each task own stage) with valid stored latents (worst 0.16). Ablations (stream s1): without mu_q the earlier tasks are kept as well (run 0.080, jump_any 0.077, flamingo_r 0.091) but the tasks not yet learned stop improving; without mu_b they are not (jump_any 0.237, flamingo_r 0.584): mu_b holds the learned tasks, mu_q the others. Recommended setting: alpha 0.99, mu_b 300, mu_q 0.5. Eps only: returns have not been checked. Per-run numbers: python tools/eps_report.py; plan and log: docs/eps_plan.md.',
        'figures': ep_figures()},
    'retention': {
        'standalone': True,
        'summary': 'Not solved. Fine-tuning on run (FB_run) loses supine (981 -> 19), flamingo_r (813 -> 395) and split (962 -> 676). Training the actor on uniform latents half of the time (actor 0.5) restores supine (~980, also with no retention term: supine is mostly default behaviour of the policy). mu_b 300-1000 brings the reward error of all old tasks back to the pretrained level and lifts flamingo_r to ~690, but split stays at 570-680 (59-70% of 962) in every setting, and mu_q above 0.01 does not help and drops flamingo_r to ~330. The run itself is kept (394-450, FB_run 441). 12 runs, 3 waves (jobs 1802637-40, 1803564-67, 1804737-40). The mu_b and mu_q terms need to be revised: with one task and no stored latents they act on a uniform sphere of latents, which does not protect the latent of split. Per-task numbers: docs/retention_plan.md (Log), evaluations in the Experiments tab.',
    },
    'sanity': {
        'summary': 'With only mu_b R^B and mu_q R^Q as the loss on F and B (runs C), the model stays at the pretrained one: reward error within 0.03 of it on all 8 tasks, orthonormality 0.43-0.47. mu_b of 100 or more also keeps B from collapsing when L_FB is switched off (error 0.29-0.34 against 0.91 without). The first version of the estimator had a noise floor at theta_old (R^B ~0.07, R^Q ~2000 instead of 0, because Sigma_old came from other states than A), and mu_q alone then pushed the model away (flip 340 against 602 for the control); with Sigma_old on the states of the step (est_same=1) the floor falls to R^Q 160-1050 and the harm goes. What does not depend on mu_b and mu_q: B drifts with the pretraining loss alone (reward error of stand 0.30 -> 0.43-0.48 after 200k updates, growing with updates x lr), and the actor drifts alone (split -48 to -188 with F and B frozen); returns differ by 50-200 per task between repeats of the same run, so single-run differences of that size in the retention study are noise. Jobs 1807646-55, 1807807-08, 1807955-62, 1808303-08; run folders logs/2026-11-01_07-04-03_FBcontinual-walker-run ... 2026-11-01_08-09-59_FBcontinual-walker-run_3 and models/ret/san*; per-run numbers in docs/sanity_plan.md.',
        'figures': [
            {'plot': 'eps', 'panel': 'only mu_b and mu_q train F and B', 'title': 'Does the model stay put when only mu_b and mu_q act?',
             'why': 'Reward error of B on run, held-out, along training (the pretrained model is at 0.33): with only the retention terms it stays there for all five runs, with Sigma_old on other states or on the same states.'},
            {'plot': 'orth', 'panel': 'only mu_b and mu_q train F and B', 'title': 'Is B still orthonormal?',
             'why': 'Orthonormality error of B (the pretrained model is at 0.43): unchanged when only the retention terms act.'},
            {'plot': 'eps', 'panel': 'L_FB off (Q loss + ortho)', 'title': 'What mu_b does when L_FB is off',
             'why': 'Without L_FB (and without mu_b) B collapses, reward error 0.9; mu_b of 100 keeps it at the pretrained level (0.33), mu_q alone does not.'},
            {'plot': 'eps', 'panel': 'pretraining loss on', 'title': 'Pretraining loss on, Sigma_old on other states (first estimator)',
             'why': 'The control (mu 0, 0) drifts from 0.33 upwards while mu_b of 1000 keeps it; this is the version with the noise floor.'},
            {'plot': 'eps', 'panel': 'pretraining loss on, Sigma_old on the same states', 'title': 'Same, Sigma_old on the states of the step (est_same)',
             'why': 'Same runs with the estimator fix; the control (mu 0, 0) is repeated here as the reference line.'},
            {'plot': 'eps', 'panel': 'drift without retention terms', 'title': 'The drift of B without any retention term',
             'why': 'The pretraining loss alone, continued from the pretrained model: the error grows with the number of updates (20k, 50k, 200k) and is smaller at a third of the learning rate.'},
            {'plot': 'eps', 'panel': 'actor only (F and B frozen)', 'title': 'With F and B frozen',
             'why': 'Reference line: F and B do not move at all (error equal to the pretrained one); the returns of the 8 tasks still move by up to 190 because the actor is trained (see the summary).'}]},
    'final-tasks': {
        'standalone': True,
        'summary': 'B alone can encode every task of the list: after a fit of B from the pretrained B, the held-out reward error is at most 0.013 for all 8 tasks with 100k labelled states, and at most 0.04 with 10k, except flamingo_r (0.11), the rarest task (satisfied in 9% of the states). The pretrained B encodes none of them well (0.29-0.78): the three built-in tasks 0.29-0.33, supine 0.34, jump_any 0.42, split 0.47, kick_l 0.67, flamingo_r 0.78. Results of the TD3 upper bounds and of the fine-tuning on one task are still running.',
        'figures': [{'type': 'bonly', 'title': 'Can B encode each task? B-only learnability',
                     'why': 'The reward error of the pretrained B, and after B alone has been fitted on the reward of the task (nothing else trained), for two numbers of labelled states. Every task ends below 0.05 except flamingo_r with 10k labels, so the new tasks are learnable by B in the sense the method needs.',
                     'legend': [['Task', 'the 8 tasks of the list: stand, run, flip (built-in) and supine, jump_any, kick_l, split, flamingo_r (defined on the observation, see Reward design).'],
                                ['Satisfied', 'share of the dataset states where the reward is at least 0.5 (run is satisfied in only 0.2% of the states).'],
                                ['pretrained B', 'held-out reward error eps of the pretrained model, with a readout fitted on the labelled states.'],
                                ['after the fit', 'eps after B alone was trained for 30k steps on the labelled states (starting from the pretrained B, fixed readout, learning rate 3e-4 with cosine decay), the readout then refitted on fresh labelled states. This is how the evaluation of a model reads a task.']]}]},
    'td3-cross': {
        'standalone': True,
        'summary': 'Not diagonal. The built-in tasks overlap strongly: the run policy earns stand 913, walk 902, flip 855, split 729 and vel8 548 (its own reward: 469), and the flip policy earns stand 932 and walk 902, so fine-tuning on run raises those tasks without any retention. The supine, kick_l, split and flamingo_r policies earn at most 262 on stand, walk, vel8, run and flip, so those are good retention tasks; the jump_any policy earns stand 761. Overlaps among the new tasks: split is earned by the flamingo_r (992), run (729), flip (674) and supine (536) policies, and supine by the split (435) policy',
        'figures': [{'type': 'crossheat', 'title': 'Return of the optimal policy of task i under the reward of task j',
                     'why': 'Each row is the TD3 upper-bound policy of one task, rolled out 20 episodes; the same trajectories are scored with the reward of every column. A policy that is good on a task it was not trained for makes that task misleading as a retention test.',
                     'legend': [['Row', 'the TD3 policy trained on the true reward of that task (offline, 1M updates, one run, walker random-exploration dataset), deterministic actions.'],
                                ['Column', 'the reward function used to score the 1000 steps of each episode (sum of the reward, maximum 1000).'],
                                ['Cell', 'mean over 20 episodes (hover for the std). The darker, the higher; the diagonal is the TD3 upper bound of the task. Columns walk and vel8 have no policy of their own.']]}]},
    'task-design': {
        'standalone': True,
        'summary': 'Selected task list (underlined in the matrix): stand, run and flip from the built-in tasks, plus five new tasks defined on the observation: supine (torso lying horizontal), jump_any (upward velocity >= 3), kick_l (left hip swinging forward >= 20 rad/s), split (thighs >= 60 degrees apart) and flamingo_r (right foot >= 0.35 off the ground, left foot on it). Largest correlation among the five new tasks: 0.08; largest between a new task and stand, run or flip: 0.19 (supine); the three kept tasks are correlated with each other (stand-run 0.88, run-flip 0.77, stand-flip 0.77), so they count as one family of tasks. Walk and vel8 are left out (|corr| 0.92 and 1.0 with run). B can encode all of them (see the family Task list: after a fit of B alone the reward error is at most 0.04 with 10k labelled states, except flamingo_r at 0.11). Still unchecked: whether a policy reaches them (the TD3 upper bounds are running); only split has been validated as a zero-shot ability of the pretrained model that is lost after fine-tuning on run.',
        'figures': [{'type': 'matrix', 'title': 'How correlated are the rewards?',
                     'why': 'Absolute Pearson correlation of the rewards over 100k dataset states (darker = more alike; hover for the value). Rows and columns are ordered by similarity, so blocks on the diagonal are groups of rewards that mean almost the same thing. Underlined: the selected list. Built-in tasks in red.'}]},
    'return-focus': {
        'summary': 'Pointing the policy at the task works: with L_rec on (lam 100) the return reaches 431 ± 18 (4 runs, mean of the last 50k updates), against 340 at the start and 329 without focus, which is the range E3 needed 1M updates for (419-438), while L_FB and the orthonormality term stay active (eps 0.05, orth_l2 0.60 against 0.43). L_rec is necessary: without it the return falls to 250-300, and with lam 30 it is 290. The focus level (0.5-1.0), the noise (0-0.5) and whether F or only the actor sees the latent all give 395-434, within the noise; a larger Q-loss weight breaks the reward fit (213 at 1.0). The other tasks do not suffer, they improve; a control without L_rec and without focus is missing to say how much of that comes from the extra L_FB training alone.',
        'figures': [
            {'plot': 'return', 'panel': 'task focus', 'title': 'Does training on the task latent raise the return?',
             'why': 'Zero-shot return on run, with the latent inferred from fresh labels (higher is better). Focus is the share of the training z replaced by the task latent; 0 is the unfocused run of the previous round. For scale: the pretrained policy is at 340 and E3 reaches 419-438 after 1M updates.'},
            {'type': 'latentcontrol', 'legend': [
                ['Pretrained model', 'The starting point of every fine-tuned model below: the FB model pretrained on the random-exploration walker dataset (fb_pretrain.py, run 2026-10-29_14-44-51_FBpretrain-walker). It was never trained on any of these rewards. Row = its zero-shot return on each task.'],
                ['Base run', 'One setting of the fine-tuning experiment, the reference one: the pretrained model trained for 500k updates on ONE task, run (B, F and the actor are all updated), with L_FB and the orthonormality term on, the reward term L_rec with weight 100 on 100k labelled states of run, and F and the actor trained only on the latent of run plus a little noise (focus 1.0, noise 0.2). Run 4 times with different random seeds; the table shows the mean of the 4. No other task was trained on: they are only evaluated.'],
                ['latent / random / gain', 'latent: the policy gets the latent inferred from 10k labelled states of the task (what the method delivers). random: it gets a random vector on the sphere instead. gain = latent minus random: how much the task latent really contributes. Each number is the mean over 20 episodes.']], 'title': 'Does the task latent really drive the policy? Control with a random latent',
             'why': 'Same checkpoints and tasks, but the policy gets a random latent instead of the one inferred from labelled states; the gain is what the task latent contributes. The built-in tasks lose 150-500 points without it. Among the new tasks only split has a clear latent-driven ability in the pretrained model (977 against 386), and it is gone after fine-tuning on run (594 against 602): that one is real forgetting. spin_back, kick_r and jump gain little from the latent at either point, and for knees_bent it even hurts after fine-tuning (287 with the latent, 601 with a random one).'},
            {'type': 'alltasks', 'legend': [
                ['First row', 'Pretrained model, zero-shot (see the table above). Every other row is a fine-tuned model of the same experiment (500k updates on run, 100k labels); the colour is the change from the first row (grey: within 20).'],
                ['lam', 'weight of the reward term L_rec that regresses the reward of run on B (0 = no L_rec).'],
                ['focus', 'share of the latents used to train F and the actor that are the latent of run (0 = none: the previous round, trained on uniform latents; 1.0 = all).'],
                ['noise', 'angular noise added around the run latent in training (0 = exactly the latent).'],
                ['actor focus 1.0', 'the actor sees the run latent in all its training samples, whatever F sees.'],
                ['Q loss 0.1 / 1.0', 'weight of the Q loss in the critic objective (default 0.01).'],
                ['Q loss only, no L_FB', 'the critic is trained on the Q loss alone, without the FB objective (the E3-like critic).'],
                ['no B(s) latents', 'F is trained without the latents taken from B of shuffled states (mix_ratio 0).'],
                ['prefit, B frozen', 'B is first fitted alone to the reward of run, then frozen while F and the actor are trained.'],
                ['Columns', 'stand, walk, vel8, run, flip are the five benchmark tasks; spin_back, kick_r, lean_a, jump, knees_bent, split are the new tasks defined on the observation (see Reward design). Return of 1000 steps; 1000 is the maximum for most.']],
             'title': 'What happens to the other tasks?',
             'why': 'Zero-shot return on every walker task at the end of training (latent inferred from fresh labels, 20 episodes), with the change from the pretrained model in colour. The five built-in tasks (left) do not suffer from the focus on run. The six columns on the right are new tasks defined for the two-task test; no run was trained on them (the latent says little about them: eps 0.4-0.8), so their returns mostly reflect the default posture of the policy and vary a lot between runs (lean_a: 29 to 978 at the same eps). They are not evidence of forgetting by themselves; see the control with a random latent below.'},
            {'plot': 'eps', 'panel': 'task focus', 'title': 'Does the task focus hurt the reward fit?',
             'why': 'Held-out error of the reward reconstruction (lower is better; the E3 reference is 0.032). With the task focus it stays at 0.03-0.06, only a little above the unfocused run (0.036).'},
            {'plot': 'orth', 'panel': 'task focus', 'title': 'Is B still orthonormal?',
             'why': 'Orthonormality error of B (the pretrained model is at 0.43). The task focus pushes it up to 0.52-0.60, against 0.43-0.44 without focus: the price of pointing the policy at the task.'},
            {'plot': 'fb', 'panel': 'task focus', 'title': 'Is the FB objective still being optimised?',
             'why': 'FB loss (lower is better). It falls further the more focus there is, but the training z differs between the curves, so the levels are not comparable; what matters is that it keeps improving.'},
            {'plot': 'return', 'panel': 'noise around the latent', 'title': 'How much noise around the task latent?',
             'why': 'Angular noise added to the task latent during training (0 = exactly the latent). Noise spreads the policy over neighbouring latents, which may help it on the latent inferred from fresh labels.'},
            {'plot': 'return', 'panel': 'who sees the task latent', 'title': 'Does F need the focus, or only the actor?',
             'why': 'Share of the task latent given to F (through L_FB and the Q loss) and to the actor, and whether F also sees the latents of B(s) of shuffled states.'},
            {'plot': 'return', 'panel': 'is L_rec needed', 'title': 'Is the reward fit needed for the return?',
             'why': 'Without L_rec (lam 0) B no longer encodes the reward, so the task latent carries no information about it. Any return gain that disappears here comes from the encoded reward.'},
            {'plot': 'return', 'panel': 'critic objective', 'title': 'What trains the critic best?',
             'why': 'The weight of the Q loss next to L_FB, the E3-like critic (Q loss only), and a B fitted first and then frozen. E3 trains the critic on the Q loss alone.'}]},
    'frozen-b': {
        'summary': 'Training F and the actor with B and the task latent frozen gives only a small gain: the return goes from about 340 to 360-370.',
        'figures': [{'plot': 'return', 'panel': '', 'title': 'Return during training',
                     'why': 'Does adding noise around the task latent (spread 0.2, against exactly the latent) change anything? Both end near 360-370 and the three runs of each overlap.'}]},
    'oracle': {
        'summary': 'With B frozen, a critic trained on the true reward ends around 390 on average, against about 350 with the implicit reward. Two runs each and a large spread between runs: the gain over the pretrained 345 is modest either way.',
        'figures': [{'plot': 'return', 'panel': '', 'title': 'Return during training',
                     'why': 'Does knowing the true reward help the critic more than the implicit reward B Sigma^-1 z? The true reward ends at 379 and 403, the implicit one at 308 and 398 (two runs each): a hint, not a difference we can rely on.'}]},
    'finetune': {
        'summary': 'Only the variants that fit B to the reward improve clearly: E3 reaches 420-440 and TD3 on the fine-tuned reward (R2) 475-485, while the actor-only and frozen-B critic variants stay around or below the pretrained 345. The ranking is the same with 10k and 100k labels.',
        'figures': [{'plot': 'return', 'panel': '10k labels', 'title': 'Return, 10k labeled states',
                     'why': 'Which way of adapting works best with few labels? The two curves that rise (E3 and R2) are the ones where B was fitted to the reward.'},
                    {'plot': 'return', 'panel': '100k labels', 'title': 'Return, 100k labeled states',
                     'why': 'Do ten times more labels change the ranking? No: the order is the same and the final returns are within about 20.'}]},
    'finetune-ablation': {
        'summary': 'Re-initialising F and the actor helps (about 450 against 438 for E3), the TD3 learning rate and target tau alone do not, and none of the variants reaches R2 (485): the gap is not explained by one factor.',
        'figures': [{'plot': 'return', 'panel': '', 'title': 'Return during training',
                     'why': 'Which difference between E3 and TD3 (warm start, learning rate and tau, or both) explains the gap? Two runs per variant; the spread between runs is up to 30.'}]},
    'lrec-vs-fit': {
        'summary': 'With L_FB switched off, L_rec alone already matches the reference (epsilon 0.030 against 0.032, over 60 runs). With L_FB and the orthonormality term on, it does so with 100k labeled states (epsilon 0.026, B still orthonormal, FB loss intact). With 10k labels it gets to 0.04-0.05 within 25k updates and then drifts up to 0.09-0.14, because the fixed labeled set is overfit; only the resolved readout stays flat (0.06).',
        'figures': [
            {'plot': 'eps', 'panel': 'headline', 'title': 'Does L_rec fit the reward as well as the reference?',
             'why': 'Error of the reward reconstruction on held-out states (lower is better); the dashed line is the E3 reference. With 100k labels L_rec reaches it and stays; with 10k labels it gets close early and then drifts up; without L_rec the reward is lost.'},
            {'plot': 'orth', 'panel': 'headline', 'title': 'Is B still orthonormal?',
             'why': 'The orthonormality error of B (the pretrained model is at 0.43). It stays at 0.43-0.48 in every run, so fitting the reward does not break the FB structure.'},
            {'plot': 'fb', 'panel': 'headline', 'title': 'Is the FB objective still being optimised?',
             'why': 'The FB loss keeps improving with L_rec: it ends at -300 to -308, against -312 without L_rec, so the reward term costs the FB objective only a few points.'},
            {'plot': 'return', 'panel': 'headline', 'title': 'What happens to the return?',
             'why': 'F and the actor train on uniform z, not on this task, so the return is not expected to improve. It stays near the pretrained level (about 340), a little lower on average (300-330) with L_rec. Each point is 10 episodes, so the curves are noisy.'},
            {'plot': 'eps', 'panel': 'lam sweep', 'title': 'Does the weight lam of L_rec matter?',
             'why': 'lam 10 is too weak to hold the fit; from lam 30 to 1000 the curves are alike, so a larger weight does not stop the late rise.'},
            {'plot': 'eps', 'panel': 'ortho_coef at lam 100', 'title': 'Does a weaker orthonormality term help?',
             'why': 'A smaller ortho_coef (1 is the default) lowers epsilon (0.069 at 0.01 against 0.139 at 1, at 500k updates), but it costs orthonormality, shown next.'},
            {'plot': 'orth', 'panel': 'ortho_coef at lam 100', 'title': 'What a weaker orthonormality term costs',
             'why': 'The orthonormality error of B for the same runs: 1.0 at ortho_coef 0.1, 2.2 at 0.01 and 3.1 at 0, against 0.44 at the default.'}]},
}


def kilo(n):
    n = int(n)
    return '%dk' % (n // 1000) if n >= 1000 else str(n)


def classify(j):
    """(family, variant, order, panel, series): jobs with the same family and variant are repeats of one configuration.
    On the Results tab a panel is one chart and a series is one line of it (same series name = same color across panels)."""
    cmd = j['command'] or ''
    if ep_is(cmd):
        return ep_class(cmd)
    if sn_is(cmd):
        return sn_class(cmd)
    if rw_is(cmd):
        return rw_class(cmd)
    if is_final(cmd):
        return final_class(cmd)
    if 'fb_continual_temp.py' in cmd:
        v, order, panel, series, ref = lrec_class(cmd)
        return ('return-focus' if is_ret(cmd) else 'lrec-vs-fit'), v, order, panel, series, ref
    if 'fb_critic_oracle.py' in cmd:
        real = flag(cmd, 'q_true_reward')
        v = 'true reward' if real == '1' else 'implicit reward'
        return 'oracle', v, 1 if real == '1' else 2, '', v
    if 'fb_continual.py' in cmd and flag(cmd, 'freeze_b') == '1':
        sp = flag(cmd, 'z_task_spread')
        v = 'spread %s' % sp
        return 'frozen-b', v, 1 if sp == '0.2' else 2, '', v
    task = flag(cmd, 'tasks') or flag(cmd, 'task') or ''
    suffix = '' if task == 'run' else ' (%s)' % task
    if 'offline_rl_approx.py' in cmd and flag(cmd, 'reward_approx') in ('true', 'lrec_detach', 'lrec_full', 'fixed_z', 'mlp'):
        ra, an = flag(cmd, 'reward_approx'), flag(cmd, 'approx_n')
        order = ['true', 'lrec_detach', 'lrec_full', 'fixed_z', 'mlp'].index(ra) * 10 + (0 if an is None or an == '100000' else 1)
        panel = ('approx_n %s' % kilo(an)) if an else 'true reward'
        return 'td3-learned', 'reward %s%s' % (ra, ', approx_n %s' % kilo(an) if an else ''), order, panel, 'reward ' + ra
    if 'offline_rl_approx.py' in cmd:
        ra, an = flag(cmd, 'reward_approx'), flag(cmd, 'approx_n')
        ref = 'R1' if ra == 'fb_pretrained' else 'R2'
        name = 'R1 TD3 on pretrained-B reward' if ref == 'R1' else 'R2 TD3 on fine-tuned-B reward'
        return ('finetune', '%s, %s labels%s' % (name, kilo(an), suffix), (4 if ref == 'R1' else 5) * 10 + (0 if an == '100000' else 1),
                '%s labels%s' % (kilo(an), suffix), name)
    ft, nl = flag(cmd, 'finetune'), flag(cmd, 'n_labeled')
    if abl(cmd):
        return 'finetune-ablation', abl(cmd), 10 + len(abl(cmd)), '', abl(cmd)
    idx = {'actor': 1, 'critic': 2, 'reward_critic': 3}[ft]
    name = {'actor': 'E1 actor only', 'critic': 'E2 critic (B frozen)', 'reward_critic': 'E3 reward regression + critic'}[ft]
    return ('finetune', '%s, %s labels%s' % (name, kilo(nl), suffix), idx * 10 + (0 if nl == '100000' else 1),
            '%s labels%s' % (kilo(nl), suffix), name)


n = 0
os.makedirs('hpc/status/tracking_family', exist_ok=True)
for raw, j in jobs.items():
    if j.get('children'):             # a job that ran several commands: its children are tracked, not the job
        continue
    if not j.get('command'):          # pending array range (or a job whose log has no 'Running:' line yet): no command to read
        if '[' not in raw:
            continue
        t, d = 'Queued array %s (%s)' % (j['arrayJob'], j['script']), \
            'Tasks %s of this array have not started yet; they appear as separate jobs when they do. Waiting reason is shown in the status column.' % j['arrayIndex']
        fam, var, order, panel, series, ref = '', '', 0, '', '', False
    else:
        t, d = describe(j)
        c = classify(j)
        fam, var, order, panel, series = c[:5]
        ref = len(c) > 5 and c[5]
    json.dump({'tracked': True, 'title': t, 'description': d, 'family': fam, 'variant': var, 'order': order, 'panel': panel, 'series': series, 'ref': ref},
              open('hpc/status/tracking/%s.json' % raw.replace('[', '').replace(']', ''), 'w'))
    json.dump({'family': fam, 'variant': var, 'order': order, 'panel': panel, 'series': series, 'ref': ref}, open('hpc/status/tracking_family/%s.json' % raw.replace('[', '').replace(']', ''), 'w'))
    n += 1
    print(raw, j['status'], '|', fam, '|', var)
print(n)
fam_docs = {k: {'title': v[0], 'order': v[1], 'description': v[2]} for k, v in FAMILIES.items()}
for k, extra in EXTRA.items():
    fam_docs[k].update(extra)
fam_docs['lrec-vs-fit']['table'] = 'eps'
fam_docs['return-focus']['table'] = 'eps'
for k, t in SETUP.items():
    fam_docs[k]['setup'] = t
json.dump(fam_docs, open('hpc/status/families.json', 'w'), indent=1)
