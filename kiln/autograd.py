"""A scalar reverse-mode autograd in about 60 lines (Chapter 4)."""
import math

class Value:
    def __init__(self, data, parents=(), op=""):
        self.data, self.grad, self._parents, self.op = float(data), 0.0, parents, op
        self._back = lambda: None

    def __add__(self, o):
        o = o if isinstance(o, Value) else Value(o)
        out = Value(self.data + o.data, (self, o), "+")
        def back(): self.grad += out.grad; o.grad += out.grad
        out._back = back; return out

    def __mul__(self, o):
        o = o if isinstance(o, Value) else Value(o)
        out = Value(self.data * o.data, (self, o), "*")
        def back(): self.grad += o.data * out.grad; o.grad += self.data * out.grad
        out._back = back; return out

    def __pow__(self, k):
        out = Value(self.data ** k, (self,), f"**{k}")
        def back(): self.grad += k * self.data ** (k - 1) * out.grad
        out._back = back; return out

    def exp(self):
        out = Value(math.exp(self.data), (self,), "exp")
        def back(): self.grad += out.data * out.grad
        out._back = back; return out

    def log(self):
        out = Value(math.log(self.data), (self,), "log")
        def back(): self.grad += out.grad / self.data
        out._back = back; return out

    def tanh(self):
        t = math.tanh(self.data); out = Value(t, (self,), "tanh")
        def back(): self.grad += (1 - t * t) * out.grad
        out._back = back; return out

    __radd__ = __add__; __rmul__ = __mul__
    def __neg__(self): return self * -1
    def __sub__(self, o): return self + (-o)
    def __truediv__(self, o): return self * o ** -1

    def backward(self):
        order, seen = [], set()
        def visit(v):
            if id(v) not in seen:
                seen.add(id(v)); [visit(p) for p in v._parents]; order.append(v)
        visit(self); self.grad = 1.0
        for v in reversed(order): v._back()

def cross_entropy(logits, target):
    """-log softmax(logits)[target], built from Value ops so gradients flow."""
    m = max(l.data for l in logits)
    exps = [(l - m).exp() for l in logits]
    return -((exps[target] / sum(exps, Value(0.0))).log())
