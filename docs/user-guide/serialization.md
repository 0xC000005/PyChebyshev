---
title: Save and load
description: Save a finished model to a file, load it without calling your function again, and choose between pickle and .pcb.
---

# Save and load

Save a finished model to a file, and load it later without calling your function again.

## Save

```python
import math
from pychebyshev import ChebyshevApproximation

def f(x):
    return math.sin(x[0]) * math.exp(-x[1])

model = ChebyshevApproximation(f, [[-1, 1], [0, 2]], [15, 15]).build()
model.save("model.pkl")
```

The other classes work the same way.

## Load

```python
loaded = ChebyshevApproximation.load("model.pkl")
print(repr(loaded))
print(loaded.eval([0.5, 1.0]) == model.eval([0.5, 1.0]))
```

```text
ChebyshevApproximation(dims=2, nodes=[15, 15], built=True)
True
```

`print(loaded)` shows more, such as the domain, so you can check that you have the right model.

Call `load()` on the class that you saved. Another class raises an error.

!!! warning "Load only files you trust"

    A pickle file can run any code when it is loaded. `load()` looks at the contents of the file, not at its
    name, so a file called `model.pcb` can still be a pickle.

## Which format { #formats }

Pickle is the default. It keeps everything except your function, but until version 1.0 another release may not be able
to load it. A `.pcb` file loads in other releases, and C and other languages can read it.

```python
model.save("model.pcb", format="binary")
portable = ChebyshevApproximation.load("model.pcb")  # same call
print(portable.eval([0.5, 1.0]) == model.eval([0.5, 1.0]))
```

```text
True
```

| | Pickle | `.pcb` |
|---|---|---|
| Classes | All four | `ChebyshevApproximation`, and `ChebyshevSpline` [with one list of node counts for all pieces](binary-format.md#which-models-can-be-saved) |
| Other releases | Warns, and may not load | Loads |
| Other languages | No | Yes: see the [file format](binary-format.md) |
| Label and derivative IDs | Kept | Lost |
| `max_derivative_order` | Kept | Back to 2 |

Pickles from 0.21.1 or older raise `ValueError`. Build those models again.

## Replacing an existing model { #replacing-an-existing-model }

`save()` overwrites the file. A crash or a full disk during the write can leave a partial file, and another
program can read it half-written. To avoid both, save under a new name in the same folder, then
replace the old file:

```python
import os

model.save("model.new.pkl")
os.replace("model.new.pkl", "model.pkl")
```

`save()` prepares the whole file in memory first, so you need enough memory for a second copy of the model.

## Label and copy

`descriptor` is a text label that shows when you print the model. `clone()` returns an independent copy.

```python
model.descriptor = "desk A, 1 January"
copy = model.clone()
copy.descriptor = "test copy"
print(model.descriptor)
```

```text
desk A, 1 January
```

Pickle and `clone()` keep the label. A `.pcb` file does not, and neither do models that you make by
adding, slicing or integrating others.

## What is not saved

Your function is not saved, and `clone()` does not copy it either. To build such a model again, set the
function first:

```python
loaded.function = f
loaded.build()
```

**A saved model does not keep your pricing function secret.** Anyone with the file can evaluate it.
