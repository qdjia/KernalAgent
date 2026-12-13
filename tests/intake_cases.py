"""Frozen 2A corpus. Expected entry is 'compute' unless explicitly overridden.
Manual reference shapes are for evaluation only. Accept only finite, pure tensor outputs.
"""
DEV = {
    "activation": ("x", "x.tanh() * x", [(5, 48)]),
    "gate": ("x,y", "x * torch.sigmoid(y)", [(4, 16), (4, 16)]),
    "offset": ("x,b", "(x + b).relu()", [(3, 24), (24,)]),
    "product": ("a,b", "torch.mm(a,b)", [(5, 9), (9, 7)]),
    "transpose": ("x,w", "x @ w.transpose(-1,-2)", [(3, 8), (7, 8)]),
    "reduce": ("x", "x - x.mean(-1,keepdim=True)", [(3, 15)]),
    "weighted": ("x,g", "x * torch.rsqrt(x.square().mean(-1,True)+1e-5) * g", [(5, 32), (32,)]),
    "scalar": ("x,g,eps=1e-6", "(x.float()*torch.rsqrt(x.float().square().mean(-1,True)+eps)).to(x.dtype)*g",
               [(7, 32), (32,), 1e-6]),
    "layout": ("x", "x.reshape(-1,8,4).transpose(1,2)", [(7, 32)]),
    "mask": ("x,m", "x.masked_fill(m,0.)", [(5, 32), 'bool']),
    "helper": ("t", "inner(t) + t", [(5, 32)]),
    "pipeline": ("a,b,c", "torch.nn.functional.silu(a @ b + c)", [(5, 9), (9, 7), (7,)]),
    "repair": ("x", "x[:,1:].reshape(-1,8)", [(5, 33)]),
}
BLIND = {
    "lookup": ("a,i", "torch.gather(a,1,i)", [(5, 32), "int64"]),
    "mixed": ("x,w,b", "torch.nn.functional.linear(x,w,b).sigmoid()", [(6, 8), (17, 8), (17,)]),
    "batched": ("u,v", "torch.bmm(u,v.transpose(1,2)).softmax(-1)", [(2, 3, 8), (2, 11, 8)]),
    "pair": ("z", "(z.mean(-1),z.abs().amax(-1))", [(3, 16)]),
    "branchless": ("p,a,b", "torch.where(p,a.log(),b.sqrt())", ["bool", (5, 32), (5, 32)]),
}
NEGATIVE = {
    "ambiguous": ("def f(x): return x.relu()\ndef g(x): return x.exp()", {}),
    "reshape": ("def f(x): return x.reshape(3,5).reshape(4,4)", {}),
    "bug": ("def f(x): return x + unknown", {}),
    "dependency": ("import missing_ka_package\ndef f(x): return x.exp()", {}),
    "conflict": ("def f(a,b): return torch.mm(a,b)", {"a":{"shape":[5,7]}, "b":{"shape":[9,3]}}),
    "dynamic": ("def f(x):\n if x.sum()>0: return x\n return -x", {}),
    "memory": ("def f(x): return x @ x.T", {"x":{"shape":[100000,4]}}),
    "constant": ("def f(m): return m.float()", {"m":{"shape":[1],"dtype":"bool"}}),
}


def program(case):
    args, expr, _ = case
    helper = "def inner(z): return torch.sigmoid(z)\n" if "inner(" in expr else ""
    return f"import torch\n{helper}def compute({args}):\n    return {expr}\n"
