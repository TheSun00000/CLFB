"""Login-node check (CPU, no training): the networks of fb_onetask_tdj.py restore an LLM-FB fbtdj_final.pickle exactly (same tree,
same shapes), and B / L / F / actor run on a few dataset-like inputs. Usage: python tools/check_tdj_ckpt.py <ckpt> <state_dim> <action_dim>"""
import os, sys, pickle
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import jax, jax.numpy as jnp
from flax import serialization
import fb_onetask_tdj as t

path, sd, ad = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
actor = t.SimpleActor(ad, t.ACTOR_HIDDEN, 1)
k = jax.random.split(jax.random.PRNGKey(0), 4)
s, a, z = jnp.zeros((1, sd)), jnp.zeros((1, ad)), jnp.zeros((1, t.Z_DIM))
tmpl = {'left': t.left_net.init(k[0], s)['params'], 'f': t.f_net.init(k[1], jnp.zeros((1, t.L_DIM)), z, a)['params'],
        'b': t.b_net.init(k[2], s)['params'], 'actor': actor.init(k[3], jnp.zeros((1, t.L_DIM)), z)['params']}
ck = pickle.load(open(path, 'rb'))
print('checkpoint keys', list(ck), 'params', list(ck['params']), 'target', list(ck['target']))
for grp, keys in (('params', ('left', 'f', 'b', 'actor')), ('target', ('left', 'f', 'b'))):
    for key in keys:
        ref = jax.tree_util.tree_map(lambda x: tuple(x.shape), serialization.to_state_dict(tmpl[key]))
        got = jax.tree_util.tree_map(lambda x: tuple(x.shape), ck[grp][key])
        assert ref == got, f'{grp}/{key}: {ref} vs {got}'
        print(f'{grp}/{key}: tree and shapes match ({len(jax.tree_util.tree_leaves(ref))} arrays)')
p = {key: serialization.from_state_dict(tmpl[key], ck['params'][key]) for key in tmpl}
x = jax.random.normal(jax.random.PRNGKey(1), (8, sd))
Bx = t.B(p['b'], x)
h = t.L(p['left'], x)
zz = t.sphere(jax.random.normal(jax.random.PRNGKey(2), (8, t.Z_DIM)))
act = actor.apply({'params': p['actor']}, h, zz)
F = t.Fs(p['f'], h, zz, act)
print('B norm', float(jnp.linalg.norm(Bx, axis=-1).mean()), '| L norm', float(jnp.linalg.norm(h, axis=-1).mean()),
      '| F', F.shape, '| Q members', [float(q) for q in (F * zz).sum(-1).mean(1)], '| |a| max', float(jnp.abs(act).max()))
W = jnp.eye(t.Z_DIM)
assert jnp.allclose(t.Fs_ad(p['f'], h, zz, act, W), F, atol=1e-4), 'adapter with W = I must equal F'
print('OK')
