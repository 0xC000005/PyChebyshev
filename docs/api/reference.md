---
title: API
description: Every class and method of PyChebyshev, with arguments, results and errors.
---

# API

The four model classes are [`ChebyshevApproximation`](#pychebyshev.ChebyshevApproximation),
[`ChebyshevSpline`](#pychebyshev.ChebyshevSpline), [`ChebyshevSlider`](#pychebyshev.ChebyshevSlider) and
[`ChebyshevTT`](#pychebyshev.ChebyshevTT). They share the same methods where they make sense.
Arithmetic (`+`, `-`, and `*` or `/` by a number) works on all of them: see [Combine trades](../user-guide/algebra.md).

`ChebyshevApproximation` and `ChebyshevSpline` also take `n_workers`: see
[Several processes](../user-guide/slow-builds.md#parallel-builds).

::: pychebyshev.ChebyshevApproximation

::: pychebyshev.ChebyshevSpline

::: pychebyshev.ChebyshevSlider

::: pychebyshev.ChebyshevTT

## Input and result types

::: pychebyshev.Domain
    options:
      heading_level: 3

::: pychebyshev.Ns
    options:
      heading_level: 3

::: pychebyshev.SpecialPoints
    options:
      heading_level: 3

::: pychebyshev.tensor_train.CrossDiagnostics
    options:
      heading_level: 3
