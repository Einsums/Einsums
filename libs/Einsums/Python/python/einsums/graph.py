#----------------------------------------------------------------------------------------------
# Copyright (c) The Einsums Developers. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
#----------------------------------------------------------------------------------------------

"""ComputeGraph Python interface.

Surface for ``einsums._core.graph`` plus a few Pythonic helpers such as
``default_pass_manager`` and ``capture``. The C-extension submodule is
loaded lazily on first attribute access, so importing ``einsums.graph``
does not by itself fire ``einsums::initialize()``.

Everything the C++ ComputeGraph exposes is reachable through this module,
including the optimizer's own vocabulary: index spaces and the registries
that hold them, provenance tags, the factorization providers and the pass
that applies them, the lossy passes and the approximation records they
leave on a graph, and save, load and bind. The helpers defined here are the
ones the C++ static factories cannot be bound as, plus ``annotate`` and
``bind``, which exist so a caller writes one statement where the bound
surface takes several.

No lossy pass is in ``default_pass_manager()``. A factorization, a
quadrature, a basis truncation or a memory cap is added by name, which is
also what makes the answer a plain pipeline computes the answer the program
wrote. The user guide's optimizer page is the narrative.
"""

import contextlib as _contextlib
import functools as _functools
import importlib as _importlib
import threading as _threading
import types as _types

_graph_patched = False
_graph_patch_lock = _threading.Lock()


def _dtype_from_backing(declare):
    """Wrap a ``Graph.declare_tensor*`` method so a read backing supplies the default ``dtype``.

    The generated method picks its element type from ``dtype=``, which defaults to float64. A
    tensor declared with a read backing has to hold what the storage holds, so the backing knows
    the answer: without this, a float32 entry declared without ``dtype=`` would be refused as a
    float64 tensor over float32 storage. An explicit ``dtype=`` is passed through unchanged, and
    refused as before when it disagrees with the storage.
    """

    @_functools.wraps(declare)
    def wrapper(self, *args, **kwargs):
        if "dtype" not in kwargs:
            backing = kwargs.get("backing")
            if backing is None:
                backing = next((a for a in args if isinstance(a, _core().TensorBacking)), None)
            dtype = backing.dtype if backing is not None else None
            if dtype is not None:
                kwargs["dtype"] = dtype
        return declare(self, *args, **kwargs)

    return wrapper


def _patch_graph(core):
    """Install the Python-side conveniences on ``Graph`` once. Idempotent and thread-safe."""
    global _graph_patched
    if _graph_patched:
        return
    with _graph_patch_lock:
        if _graph_patched:
            return
        for method in ("declare_tensor", "declare_tensor_over"):
            setattr(core.Graph, method, _dtype_from_backing(getattr(core.Graph, method)))
        # Last: a thread that sees it set uses Graph without taking the lock.
        _graph_patched = True


def _core():
    """Resolve and cache the compiled ``einsums._core.graph`` submodule.

    Helpers defined in this file reference C-extension classes such as
    ``PassManager`` and ``CaptureContext`` by name, but Python only
    triggers ``__getattr__`` for attribute access on the module from
    outside. Unqualified-name lookups inside helpers go straight to
    module globals, which are empty until the lazy loader has cached
    something. So helpers reach the C extension through this small
    accessor instead.
    """
    core = _importlib.import_module("._core.graph", "einsums")
    _patch_graph(core)
    return core


def __getattr__(name):
    """PEP 562 lazy attribute access, mirroring ``einsums/__init__.py``.

    Looking up ``einsums.graph.<Name>`` for the first time imports the
    compiled ``einsums._core.graph`` submodule, fetches the attribute,
    caches it in this module's globals so subsequent lookups skip
    ``__getattr__``, and returns it.

    The dunder/private short-circuit avoids re-entry when Python's
    import machinery probes for things like ``__path__``.

    Copy-paste template for new ``einsums.<sub>`` shells: change
    ``"._core.graph"`` to ``"._core.<sub>"``.
    """
    if name.startswith("_"):
        raise AttributeError(name)
    attr = getattr(_core(), name)
    globals()[name] = attr
    return attr


def default_pass_manager(max_memory=None):
    """Return a fresh PassManager pre-loaded with the canonical pass list.

    Mirrors the C++ ``cg::PassManager::create_default()`` helper. The
    binding can't expose the static factory directly because PassManager
    holds a vector of non-copyable unique_ptrs, so we construct an empty
    one and call ``populate_default()`` in-place.

    Parameters
    ----------
    max_memory : int or str, optional
        The memory budget this pipeline plans against, in place of
        ``einsums.rc.max_memory``: bytes as an int, or a size as the option
        takes it (``"4GB"``, ``"512mb"``). Every budget-derived decision of
        its passes uses it, and the graph's replays are held to it
        (``Graph.planned_memory_budget()``, ``RunMetrics.budget_bytes``).
        ``None``, the default, plans against the option; ``0`` plans with
        no budget.
    """
    pm = _core().PassManager()
    pm.populate_default()
    if max_memory is not None:
        if isinstance(max_memory, bool) or not isinstance(max_memory, (int, str)):
            raise TypeError(f"max_memory must be bytes as an int or a size string, not {type(max_memory).__name__}")
        if isinstance(max_memory, int):
            if max_memory < 0:
                raise ValueError(f"max_memory must not be negative, got {max_memory}")
            max_memory = f"{max_memory}b"
        pm.set_max_memory(max_memory)
    return pm


def analysis_pass_manager():
    """Return a PassManager holding only the read-only passes.

    Analysis and diagnostic passes, in their default-pipeline order. Running
    it changes nothing an executor can observe, so it is safe on a graph in
    any state, including one just loaded from a file and not yet re-planned.

    Mirrors ``cg::PassManager::analysis_pass_manager()``; built in place for
    the same reason ``default_pass_manager`` is.
    """
    pm = _core().PassManager()
    pm.populate_analysis()
    return pm


def structural_pass_manager():
    """Return a PassManager holding only the machine-independent rewrites.

    This is the phase whose output a saved graph persists, so it is what to
    run before ``save_graph`` and what a load deliberately does *not* re-run.

    Mirrors ``cg::PassManager::structural_pass_manager()``.
    """
    pm = _core().PassManager()
    pm.populate_structural()
    return pm


def resource_pass_manager():
    """Return a PassManager holding only the machine-dependent node-set changes.

    Tiling, GPU placement, distribution planning, slicing and SUMMA expansion.
    Never saved, always re-derived, so this and ``tuning_pass_manager`` are
    the two a caller runs over a loaded graph::

        g = cg.load_graph("ccsd.eig.json")
        cg.bind(g, {"t2": t2, "fock": f})
        g.apply(cg.resource_pass_manager())
        g.apply(cg.tuning_pass_manager())
        g.execute()

    Mirrors ``cg::PassManager::resource_pass_manager()``.
    """
    pm = _core().PassManager()
    pm.populate_resource()
    return pm


def tuning_pass_manager():
    """Return a PassManager holding only the schedule, memory and batching passes.

    Mirrors ``cg::PassManager::tuning_pass_manager()``. See
    ``resource_pass_manager`` for the load path the two belong to.
    """
    pm = _core().PassManager()
    pm.populate_tuning()
    return pm


# Python-side stack of graphs currently being captured. The C++
# CaptureContext owns the authoritative capture state, but its ``graph()``
# accessor isn't bound to Python. Operator helpers in
# ``einsums/__init__.py`` need the active graph so they can allocate
# intermediate outputs for expressions like ``A + B`` and ``A @ B`` via
# ``graph.create_zero_tensor`` instead of the process-owned
# ``_core.create_zero_tensor``. Graph-owned intermediates outlive
# ``graph.execute()``; process-owned ones can be GC'd mid-chain, which
# surfaces as "tensor ... appears to have been destroyed".
_capture_graph_stack = []


def current_graph():
    """Return the innermost graph currently being captured, or ``None``.

    Used by the numpy-ergonomics operators to decide where to allocate
    operator outputs. ``None`` means we're not inside ``cg.capture``, so
    eager process-owned allocation is correct.
    """
    return _capture_graph_stack[-1] if _capture_graph_stack else None


def private_space_registry(graph):
    """Give ``graph`` a ``SpaceRegistry`` of its own and return it.

    The default registry is process-global, which is what makes a saved graph's
    space names resolvable on load and what makes two unrelated callers in one
    process share a namespace. Sharing is only safe while every caller means
    the same thing by a name: a registry refuses a second declaration of one
    name with different content rather than overwriting it, so two programs at
    two problem sizes registering a space whose typical extent is DERIVED from
    the space it sits inside are a conflict, not a redeclaration.

    A caller that does not save the graph has no use for the shared namespace
    and should take one of these instead, which is one line at the top of the
    program. A caller that does save reads the file back with
    ``load_graph_into(path, registry)`` against the same registry.

    The binding keeps the registry alive for as long as the graph holds it, so
    the returned object does not have to be stored to stay valid; it is
    returned because a caller usually wants to register spaces in it.
    """
    registry = _core().SpaceRegistry()
    graph.set_space_registry(registry)
    return registry


def _resolve_space(registry, space):
    """Turn one entry of an ``annotate`` spaces argument into a ``SpaceId``.

    Accepts a name, which is the spelling the design puts in user code, or a
    ``SpaceId`` already in hand, which is what a caller that looked one up
    keeps. An unregistered name is an error rather than an implicit
    registration: a space's scale symbol and growth class are what the cost
    model reads, and inventing them from a name would put numbers in a
    scaling report that nobody declared.
    """
    if isinstance(space, str):
        found = registry.find(space)
        if found is None:
            known = ", ".join(sorted(registry.space(i).name for i in registry.ids))
            raise KeyError(
                f"no index space named '{space}' is registered; "
                f"registered spaces are: {known or '(none)'}"
            )
        return found
    return space


def view(parent, axes):
    """A graph-registered view of ``parent``, one entry of ``axes`` per parent axis.

    Each entry is a ``(lo, hi)`` range, ``(-1, -1)`` for the whole axis, or the
    name of a space. A name selects that part's block of an axis annotated with
    a direct sum (``SpaceRegistry.declare_direct_sum``); naming the axis's own
    space takes all of it. The view's axes are annotated with the spaces they
    select, so a contraction over the view binds its letters to them.

    Must be called inside ``capture``::

        reg.declare_direct_sum("ri", [("obs", nbf), ("cabs", ncabs)])
        cg.annotate(K, ["ri", "ri"], graph=g)
        with cg.capture(g):
            K_oc = cg.view(K, ["obs", "cabs"])     # K[:nbf, nbf:]
            K_c = cg.view(K, ["cabs", (-1, -1)])   # K[nbf:, :]
    """
    core = _core()
    axes = list(axes)
    if not any(isinstance(a, str) for a in axes):
        return core.view(parent, axes)
    ranges = [(-1, -1) if isinstance(a, str) else tuple(a) for a in axes]
    spaces = [a if isinstance(a, str) else "" for a in axes]
    return core.view_subspaces(parent, ranges, spaces)


def _resolve_tag(tag):
    """Turn an ``annotate`` tag argument into a ``ProvenanceTag``.

    Accepts the three spellings a caller reaches for, in order of how often:

    * a string, which is the name alone (``tag="identity"``);
    * a mapping with a ``"name"`` key, whose other entries are the attributes
      (``tag={"name": "eri", "basis": "cc-pvdz"}``);
    * a ``ProvenanceTag`` already in hand.

    Attribute values are stringified, because the tag vocabulary is text: a
    number written into an attribute is a label, not a quantity, and letting
    one through as an int would make the saved form depend on the caller's
    type rather than on what they meant.
    """
    core = _core()
    if isinstance(tag, core.ProvenanceTag):
        return tag
    if isinstance(tag, str):
        return core.provenance_tag(tag, [])
    try:
        name = tag["name"]
    except (TypeError, KeyError):
        raise TypeError(
            "cg.annotate tag= takes a name, a mapping with a 'name' key, or a "
            f"ProvenanceTag; got {tag!r}"
        ) from None
    attributes = [(str(k), str(v)) for k, v in tag.items() if k != "name"]
    return core.provenance_tag(str(name), attributes)


def annotate(tensor, spaces=None, tag=None, backing=None, graph=None):
    """Annotate a tensor with what its axes range over, what it is, where it lives, or any of these.

    ``spaces`` is one entry per axis, in axis order, each a registered space
    NAME or a ``SpaceId``. Names are the user-facing spelling: an id is a
    handle into one registry and means nothing against another, while a name
    is what a person writes and what a saved graph carries.

    ``tag`` says what the tensor IS, which is a different question from how big
    it is and the one a pass that wants to RECOGNIZE something has to ask.
    ``DeltaElimination`` looks for ``"identity"``; a factorization provider
    looks for its own name. Spell it as a name, or as a mapping carrying
    ``"name"`` plus attributes::

        cg.annotate(delta, tag="identity")
        cg.annotate(eri, spaces=("occ", "occ", "virt", "virt"),
                    tag={"name": "eri", "basis": "cc-pvdz"})

    A tag is a DECLARATION and is never inferred from a tensor's contents. A
    pass could notice that a tensor happens to hold an identity today, and that
    would be wrong in a way easy to miss: a structural rewrite is what a saved
    graph keeps, and a later bind may put a different tensor behind the same
    name.

    ``graph`` defaults to the graph currently being captured. Annotation is a
    declaration about a tensor, but it is stored on the graph's handle for
    that tensor, so there has to be a graph to store it on::

        occ = registry.register_space(cg.index_space("occ", "o"))
        virt = registry.register_space(cg.index_space("virt", "v"))

        g = cg.Graph("ccsd")
        with cg.capture(g):
            cg.annotate(T2, ("occ", "occ", "virt", "virt"))
            einsums.einsum("ijab <- ijcd ; cdab", R2, T2, Vvvvv)

    ``backing`` says where the tensor LIVES when the graph reads it rather than
    holding it: a ``TensorBacking`` built by the module that knows the storage,
    such as ``einsums.io.etn(path, entry)`` for an entry of a ``.etn`` file. The
    tensor must be declared on the graph and still deferred; every replay then
    fills it from the storage, and the caller never holds it. A backed tensor is
    read-only to the graph and has nothing to bind. It is a separate question
    from ``tag``, and a tensor may carry both::

        B = g.declare_tensor("B_vv", [naux, nvir, nvir], dtype="float64")
        cg.annotate(B, tag="eri", backing=einsums.io.etn("ints.etn", "B_vv"), graph=g)

    A backing alone can be given when the tensor is declared, as
    ``g.declare_tensor("B_vv", dims, backing=einsums.io.etn("ints.etn", "B_vv"))``.

    A backing built with ``write=True`` is the other direction: the graph
    PRODUCES the tensor and the storage receives it. Annotating it creates the
    file if needed and reserves the entry at the tensor's shape and dtype; an
    entry that already has that shape and dtype is reused, and one of another
    shape or dtype is refused. A graph with a write backing that nothing writes
    fails ``verify()``, and so does a write to a tensor whose backing is only
    read. The tensor is stored once, after its last writer; when
    ``SlabStreaming`` can produce it a block at a time, each block goes straight
    to the storage and the tensor is never held whole::

        T2 = g.declare_tensor("T2", [nocc, nocc, nvir, nvir], dtype="float64")
        cg.annotate(T2, backing=einsums.io.etn("amps.etn", "T2", write=True), graph=g)

    Annotate BEFORE the operations that use the tensor are captured: capture
    reads the annotation off the handle to bind each contraction's letters,
    and one that arrives afterwards does not reach nodes already recorded.
    ``SpacePropagation`` and the diagnostic passes read the handles as they
    stand when they run, so a late annotation still reaches them.

    Returns ``tensor``, so an annotation can wrap an allocation in one line.
    """
    if spaces is None and tag is None and backing is None:
        raise TypeError("cg.annotate needs spaces=, tag=, backing=, or a combination; it was given none")

    g = graph if graph is not None else current_graph()
    if g is None:
        raise RuntimeError(
            "cg.annotate needs a graph to store the annotation on: pass graph=..., "
            "or call it inside cg.capture(...)"
        )
    if spaces is not None:
        registry = g.space_registry
        g.annotate_spaces(tensor, [_resolve_space(registry, s) for s in spaces])
    if tag is not None:
        g.annotate_tag(tensor, _resolve_tag(tag))
    if backing is not None:
        g.annotate_backing(tensor, backing)
    return tensor


def bind(graph, mapping):
    """Bind several manifest slots at once, as ONE transaction.

    ``mapping`` is ``{manifest name: tensor}``::

        g = cg.load_graph("ccsd.eig")
        cg.bind(g, {"t1": T1, "t2": T2, "fock": F})
        g.optimize()
        g.execute()

    This is not the same as calling ``graph.bind(name, tensor)`` once per slot,
    and the difference matters exactly when it is most wanted. A dim symbol is a
    constraint ACROSS slots: ``nv`` is one extent wherever it appears, so moving a
    graph to a different-sized problem means every slot has to be read before any
    of them is repointed. Bound one at a time, the second call solves against an
    interface the first has already half-moved, and the graph is refused with
    operands that "describe two different problems".

    The single-slot ``graph.bind`` remains right for what it was built for: a
    same-shape pointer swap, where no symbol moves and order cannot matter.

    Nothing is repointed unless every slot reconciles, so a refusal leaves the
    graph exactly as it was. Every tensor in ``mapping`` must stay alive until
    this returns.
    """
    if not isinstance(mapping, dict):
        raise TypeError(f"cg.bind expects a dict of {{name: tensor}}, got {type(mapping).__name__}")
    graph.bind_begin()
    for name, tensor in mapping.items():
        graph.bind_add(name, tensor)
    graph.bind_commit()
    return graph


# The eviction rules ``evict=`` names, and the C++ enumerator behind each.
_ACCELERATOR_EVICTIONS = {"oldest": "Oldest", "largest_error": "LargestError"}

# The methods ``method=`` names, with the C++ enumerator and the default history of each.
_ACCELERATOR_METHODS = {"diis": ("Diis", 8), "crop": ("Crop", 3)}

# The places ``history=`` names, and the C++ enumerator behind each.
_ACCELERATOR_HISTORIES = {"memory": "Memory", "disk": "Disk"}


def _accelerator_history(history, buffer):
    """The C++ enumerator of ``history`` and the bytes of ``buffer``, as :func:`accelerate` describes the two."""
    if history not in _ACCELERATOR_HISTORIES:
        raise ValueError(f"history must be one of {sorted(_ACCELERATOR_HISTORIES)}, got {history!r}")
    if buffer is None:
        buffer = "256MB"
    elif history != "disk":
        raise ValueError('buffer is what a history on disk is read through; it needs history="disk"')
    elif isinstance(buffer, bool) or not isinstance(buffer, (int, str)):
        raise TypeError(f"buffer must be bytes as an int or a size string, not {type(buffer).__name__}")
    if isinstance(buffer, str):
        try:
            buffer = _core()._accelerator_buffer_bytes(buffer)
        except RuntimeError as error:
            raise ValueError(f"buffer is not a size: {error}") from None
    if buffer < 0:
        raise ValueError(f"buffer must not be negative, got {buffer}")
    return getattr(_core().AcceleratorHistory, _ACCELERATOR_HISTORIES[history]), buffer


def _accelerator_options(k=8, rcond=None, *, start=1, evict="oldest", restart=None, beta=0.0):
    """Check the options :func:`accelerate` describes; ``None``, for off, becomes the 0 the accelerators use."""
    if k < 1 or (k == 1 and beta == 0.0):
        raise ValueError(f"an accelerator needs a history of at least 2, or of 1 with a nonzero beta for plain damping, got k={k}")
    if rcond is not None and not 0.0 <= rcond < 1.0:
        raise ValueError(f"the accelerator's conditioning threshold must be in [0, 1), got rcond={rcond}")
    if start < 1:
        raise ValueError(f"an accelerator can extrapolate from step 1 at the earliest, got start={start}")
    if evict not in _ACCELERATOR_EVICTIONS:
        raise ValueError(f"evict must be one of {sorted(_ACCELERATOR_EVICTIONS)}, got {evict!r}")
    if restart is not None and not 1.0 < restart < float("inf"):
        raise ValueError(f"the accelerator's restart factor must be finite and above 1, or None for never, got restart={restart}")
    if not float("-inf") < beta < float("inf"):
        raise ValueError(f"the accelerator's mixing parameter must be finite, got beta={beta}")
    return _types.SimpleNamespace(k=k, rcond=float(rcond or 0.0), start=start, evict=evict, restart=float(restart or 0.0),
                                  beta=float(beta))


def _accelerator_pairs(pairs, weights, carry):
    """Every pair, the carried ones last, and the weight of each, which is 0 for a carried one."""
    pairs, carry = list(pairs), list(carry or [])
    if not pairs:
        raise ValueError("an accelerator needs at least one (amplitude, step) pair")
    weights = [1.0] * len(pairs) if weights is None else [float(w) for w in weights]
    if len(weights) != len(pairs):
        raise ValueError(f"an accelerator needs one weight for each of the {len(pairs)} pairs, got {len(weights)}")
    if not all(0.0 < w < float("inf") for w in weights):
        raise ValueError(f"an accelerator's weight must be finite and above 0, got {weights}; a pair with no say goes in carry=")
    return pairs + carry, weights + [0.0] * len(carry)


def _no_diagnostics():
    """The fields of :class:`AcceleratorDiagnostics` as they stand before a step."""
    return _types.SimpleNamespace(coefficients=[], error_norm=0.0, rcond=1.0, history_size=0, evicted=False,
                                  restarted=False, dropped_singular=0, dropped_ill_conditioned=0)


def _difference_rcond(np, gram):
    """Conditioning of the unit-length differences ``e_i - e_newest``, from the errors' Gram matrix."""
    d = gram[:-1, :-1] - gram[:-1, -1:] - gram[-1:, :-1] + gram[-1, -1]
    squared = np.diag(d)
    if not np.all(squared > 0.0):
        return 0.0
    length = np.sqrt(squared)
    d = d / np.outer(length, length)
    try:
        value = 1.0 / (np.linalg.norm(d, 1) * np.linalg.norm(np.linalg.inv(d), 1))
    except np.linalg.LinAlgError:
        return 0.0
    return float(value) if np.isfinite(value) else 0.0


class _PyDiis:
    """Pure-Python Pulay DIIS, the reference the C++ accelerator is checked against.

    This was the shipping implementation; :class:`DIISAccelerator` replaced it
    with one C++ entry call per step. It stays because it is the oracle the
    differential tests compare against, and nothing else uses it.

    Accelerates the ``t <- t + step`` update a loop body performs by keeping a
    short history of (amplitude, step) snapshots and replacing the amplitudes
    with the least-squares extrapolant between replays. The error vector is
    the update step itself, the standard coupled-cluster choice; iterations
    whose update the body computes anyway get DIIS for the cost of a K-sized
    host-side solve.

    Every ``(amplitude, step)`` tensor must be readable between replays: the
    user-visible amplitudes qualify, and the step tensors must be EAGER
    (process-owned), not graph-owned intermediates, which are invisible
    outside the graph. Everything tensor-sized runs on einsums operations -
    history snapshots and the extrapolation are ``axpby`` (the amplitudes
    update IN PLACE, so the pointers the graph captured stay valid), the B
    entries are ``dotc`` inner products (conjugated, so complex dtypes are
    exact; coefficients are real), and the K-sized system solves with
    ``gesv``. Only scalar reads cross to Python, and those scalars are
    cached across replays (a step adds one snapshot, so only one row of B
    is new) and staged in a small numpy scratch before the solve - the
    (K+1)^2 assembly is host-side bookkeeping over already-read Python
    floats, and doing it element by element through pybind indexing cost
    more than the dots it was assembling. A singular B drops the oldest
    history pair and retries; B is normalized by its largest element before
    the solve. The options are the ones :func:`accelerate` describes.
    """

    def __init__(self, pairs, k=8, rcond=None, *, weights=None, carry=None, **options):
        self._options = _accelerator_options(k, rcond, **options)
        self._pairs, self._weights = _accelerator_pairs(pairs, weights, carry)
        self._diagnostics = _no_diagnostics()
        self._steps_taken = 0
        # Since the history was last started; it need not belong to a snapshot still held.
        self._smallest_error = float("inf")
        self._T = []
        self._E = []
        self._dots = None  # lazily-created per-pair scalar workspaces for dotc
        # Inner products of live history pairs, keyed by snapshot id. A step
        # adds ONE new snapshot, so only its row of B is new; the rest is
        # cached raw (normalization happens on the per-build copy). Measured
        # on DLPNO's folded loop, rebuilding B from scratch was most of the
        # accelerator's cost.
        self._ids = []
        self._next_id = 0
        self._dot_cache = {}

    @property
    def history_size(self):
        """Snapshots currently held, which ramps to ``k`` and can drop on a singular B or a restart."""
        return len(self._T)

    @property
    def diagnostics(self):
        """What the last step did, with the fields of :class:`AcceleratorDiagnostics`."""
        return self._diagnostics

    def wrap(self, condition=None):
        """Return a loop predicate: evaluate ``condition``, then take a DIIS step.

        The returned callable has the ``add_loop`` condition signature
        (iteration index -> bool). ``condition=None`` always continues, i.e.
        the loop runs to its max_iterations. The DIIS step is skipped once
        the condition reports convergence - the loop is over, extrapolating
        would only perturb the converged amplitudes.
        """

        def predicate(it):
            keep_going = condition(it) if condition is not None else True
            if keep_going:
                self.step()
            return keep_going

        return predicate

    def step(self):
        """Push the current (amplitudes, steps) and extrapolate in place."""
        ein = _importlib.import_module("einsums")
        np  = _importlib.import_module("numpy")
        la  = ein.linalg

        if self._dots is None:
            self._dots = [ein.zeros((1,), dtype=str(e.dtype)) for _, e in self._pairs]

        # Snapshot the current state: einsums copies, one per pair component.
        # A full history recycles the evicted snapshot's tensors instead of
        # allocating: zeros_like pays an allocation plus a zero-fill pass that
        # the axpby overwrite makes pure waste, once per component per replay.
        recycled = None
        report = self._diagnostics = _no_diagnostics()
        report.evicted = len(self._T) >= self._options.k
        if report.evicted:
            victim = 0
            if self._options.evict == "largest_error":
                # max returns the first of equals, which is the oldest.
                victim = max(range(len(self._T)), key=lambda s: self._inner_product(la, s, s))
            recycled = (self._T.pop(victim), self._E.pop(victim))
            self._ids.pop(victim)
        snap_t, snap_e = [], []
        for c, (t, e) in enumerate(self._pairs):
            st = recycled[0][c] if recycled is not None else ein.zeros_like(t)
            la.axpby(1.0, t, 0.0, st)
            snap_t.append(st)
            if not self._weights[c] and not self._options.beta:
                # A carried pair's step has no say in the coefficients.
                snap_e.append(None)
                continue
            se = recycled[1][c] if recycled is not None else ein.zeros_like(e)
            la.axpby(1.0, e, 0.0, se)
            snap_e.append(se)
        self._T.append(snap_t)
        self._E.append(snap_e)
        self._ids.append(self._next_id)
        self._next_id += 1
        live = set(self._ids)
        for key in [key for key in self._dot_cache if key[0] not in live or key[1] not in live]:
            del self._dot_cache[key]

        report.error_norm = float(np.sqrt(self._inner_product(la, -1, -1)))
        report.coefficients = [1.0]
        if self._options.restart:
            if report.error_norm > self._options.restart * self._smallest_error:
                del self._T[:-1], self._E[:-1], self._ids[:-1]
                self._smallest_error = report.error_norm
                report.restarted = True
            else:
                self._smallest_error = min(self._smallest_error, report.error_norm)
        if self._steps_taken >= self._options.start:
            self._extrapolate(ein, np, la, report)
        if self._options.beta:
            # A step that did not extrapolate has one coefficient, for the newest snapshot.
            for c, (t, step) in enumerate(self._pairs):
                mixed = str(step.dtype) != str(t.dtype)
                for coeff, errors in zip(report.coefficients, self._E[-len(report.coefficients):]):
                    e = errors[c]
                    if mixed:
                        # axpby takes one dtype, and this pair has two.
                        e = ein.zeros_like(t)
                        np.asarray(e)[...] = np.asarray(errors[c])
                    la.axpby(self._options.beta * coeff, e, 1.0, t)
        self._steps_taken += 1
        report.history_size = len(self._T)

    def _inner_product(self, la, p, q):
        """``Re<e_p, e_q>`` summed over the components with their weights, cached by snapshot identity."""
        key = (self._ids[p], self._ids[q])
        v = self._dot_cache.get(key)
        if v is None:
            v = 0.0
            for c, (work, weight) in enumerate(zip(self._dots, self._weights)):
                if weight:
                    la.dotc(work, self._E[p][c], self._E[q][c])
                    v += weight * complex(work[0]).real
            self._dot_cache[key] = v
        return v

    def _drop_oldest(self):
        self._T.pop(0)
        self._E.pop(0)
        self._ids.pop(0)

    def _extrapolate(self, ein, np, la, report):
        while len(self._T) >= 2:
            m = len(self._T)
            # B[p,q] = sum over components of Re<e_p, e_q> (dotc conjugates,
            # so this is exact for complex amplitudes). Coefficients are real,
            # so B itself is a real matrix regardless of amplitude dtype. The
            # dots are einsums ops; only cached scalars land in the numpy B,
            # which exists because assembling a (k+1)^2 host-side matrix
            # element by element through pybind indexing swamped the dots.
            B_np = np.zeros((m + 1, m + 1))
            for p in range(m):
                for q in range(p, m):
                    B_np[p, q] = B_np[q, p] = self._inner_product(la, p, q)
            scale = float(np.abs(B_np[:m, :m]).max())
            if scale > 0.0:
                B_np[:m, :m] /= scale
            rcond = _difference_rcond(np, B_np[:m, :m])
            if rcond < self._options.rcond:
                self._drop_oldest()
                report.dropped_ill_conditioned += 1
                continue
            B_np[:m, m] = B_np[m, :m] = -1.0
            B = ein.zeros((m + 1, m + 1), dtype="float64")
            np.asarray(B)[...] = B_np
            rhs = ein.zeros((m + 1,), dtype="float64")
            rhs[m] = -1.0

            try:
                la.gesv(B, rhs)
            except RuntimeError:
                # Singular subspace: forget the oldest pair and retry.
                self._drop_oldest()
                report.dropped_singular += 1
                continue

            # t <- sum_s c_s T_s, in place on the live amplitude tensors.
            coeff = np.asarray(rhs).copy()
            report.rcond = rcond
            report.coefficients = coeff[:m].tolist()
            for c, (t, _) in enumerate(self._pairs):
                la.axpby(float(coeff[0]), self._T[0][c], 0.0, t)
                for s in range(1, m):
                    la.axpby(float(coeff[s]), self._T[s][c], 1.0, t)
            return


# The letter that ends the name of the C++ function for each element type.
_ACCELERATOR_LETTER_FOR_DTYPE = {"float32": "f", "float64": "d", "complex64": "c", "complex128": "z"}

# The operand classes an accelerator accepts, by the letter that ends their names.
_ACCELERATOR_DENSE_OPERANDS = ("RuntimeTensor", "RuntimeTensorView")
_DTYPE_FOR_LETTER = {"F": "float32", "D": "float64", "C": "complex64", "Z": "complex128"}


def _accelerator_dtype(pairs):
    """The one element type of every tensor in ``pairs``, after checking that an accelerator can take them."""
    dtypes = set()
    for amplitude, step in pairs:
        dense = []
        for operand in (amplitude, step):
            name = type(operand).__name__
            stem, dtype = name[:-1], _DTYPE_FOR_LETTER.get(name[-1:])
            if dtype is None or stem not in (*_ACCELERATOR_DENSE_OPERANDS, "TiledRuntimeTensor"):
                raise TypeError(f"an accelerator takes dense runtime tensors, their views and tiled runtime tensors, got {name}")
            dtypes.add(dtype)
            dense.append(stem in _ACCELERATOR_DENSE_OPERANDS)
        if dense[0] != dense[1]:
            raise TypeError("the amplitude and the step of a pair must both be dense or both be tiled")
    if len(dtypes) > 1:
        raise TypeError(f"every tensor of an accelerator must have the same dtype, got {', '.join(sorted(dtypes))}")
    return dtypes.pop()


class Accelerator:
    """A convergence accelerator for fixed-point iterations captured as graph loops.

    Accelerates the ``t <- t + step`` update a loop body performs by keeping a
    short history of (amplitude, step) snapshots and replacing the amplitudes
    with the least-squares extrapolant between replays. The error vector is the
    update step itself, the standard coupled-cluster choice; iterations whose
    update the body computes anyway are accelerated for the cost of a K-sized
    host-side solve.

    Construct via :func:`accelerate`, or :func:`diis` for that method, and install with :meth:`wrap`::

        acc = cg.accelerate([(t1, rd1), (t2, rd2)], method="crop")
        body = g.add_loop("iter", 100, acc.wrap(converged))

    The step itself is one call into ``Accelerator<T>``: the snapshot
    copies, the new row of B, the normalized bordered solve and the
    extrapolation all happen in C++, where they cost no per-operand pybind
    dispatch. What crosses the boundary per step is this one call, whatever the
    pair count - and a DLPNO-(T) iteration hands the accelerator several hundred
    pairs. DIIS is unchanged from :class:`_PyDiis` op for op, which is
    what the differential tests pin.

    Every ``(amplitude, step)`` tensor must be readable between replays: the
    user-visible amplitudes qualify, and the step tensors must be EAGER
    (process-owned), not graph-owned intermediates, which are invisible outside
    the graph. :meth:`step` uses the storage a dense operand held when the
    accelerator was constructed, so it must not be rebound or resized afterwards;
    this object keeps a reference to every operand, so they stay alive. A step
    captured with :func:`accelerator_step` finds its operands through the graph instead
    and follows ``graph.rebind``. Both kinds of step share one history.

    The options are the ones :func:`accelerate` describes, and :attr:`diagnostics`
    says what the last step did.
    """

    def __init__(self, pairs, k=None, rcond=None, *, method="diis", weights=None, carry=None, history="memory", buffer=None,
                 **options):
        if method not in _ACCELERATOR_METHODS:
            raise ValueError(f"method must be one of {sorted(_ACCELERATOR_METHODS)}, got {method!r}")
        kind, usual = _ACCELERATOR_METHODS[method]
        o = _accelerator_options(usual if k is None else k, rcond, **options)
        place, buffer_bytes = _accelerator_history(history, buffer)
        self._pairs, self._weights = _accelerator_pairs(pairs, weights, carry)
        dtype = _accelerator_dtype(self._pairs)
        core = _core()
        self._acc = getattr(core, f"_make_accelerator_{_ACCELERATOR_LETTER_FOR_DTYPE[dtype]}")(
            getattr(core.AcceleratorMethod, kind), o.k, o.rcond, o.start,
            getattr(core.AcceleratorEviction, _ACCELERATOR_EVICTIONS[o.evict]), o.restart, o.beta, place,
            buffer_bytes)
        for (amplitude, step), weight in zip(self._pairs, self._weights):
            core.accelerator_add_pair(self._acc, amplitude, step, weight)

    @classmethod
    def _of(cls, accelerator):
        """The shell over an accelerator a graph already holds."""
        shell = cls.__new__(cls)
        shell._acc, shell._pairs, shell._weights = accelerator, None, None
        return shell

    def reset(self):
        """Forget every snapshot, so that the next step is the first again."""
        self._acc.reset()

    @property
    def method(self):
        """``"diis"`` or ``"crop"``."""
        core = _core()
        return next(name for name, (kind, _) in _ACCELERATOR_METHODS.items()
                    if getattr(core.AcceleratorMethod, kind) == self._acc.method)

    @property
    def history_size(self):
        """Snapshots currently held, which ramps to ``k`` and can drop on a singular B or a restart."""
        return self._acc.history_size

    @property
    def history_bytes(self):
        """The bytes of memory the history takes now.

        For one on disk that is its buffer. In memory, a full history holds ``k`` copies of every amplitude and step, without
        the steps of carried pairs unless ``beta`` mixes them in. A graph counts
        a full history, or the buffer, in ``resident_bytes``, and so against its memory budget,
        when one of its nodes takes the step (:func:`accelerator_step`). It cannot
        see one that steps through :meth:`wrap` or :meth:`step`.
        """
        return self._acc.history_bytes

    @property
    def history_disk_bytes(self):
        """The bytes of disk a history on disk takes, from its first step on; 0 for one in memory."""
        return self._acc.history_disk_bytes

    @property
    def diagnostics(self):
        """What the last step did, as an :class:`AcceleratorDiagnostics`.

        ``coefficients`` (oldest snapshot first), ``error_norm``, ``rcond``,
        ``history_size``, ``evicted``, ``restarted``, ``dropped_singular`` and
        ``dropped_ill_conditioned``. Each read is a copy, so one kept from an
        earlier step stays as it was.
        """
        return self._acc.diagnostics

    def wrap(self, condition=None):
        """Return a loop predicate: evaluate ``condition``, then take a step.

        The returned callable has the ``add_loop`` condition signature
        (iteration index -> bool). ``condition=None`` always continues, i.e.
        the loop runs to its max_iterations. The step is skipped once
        the condition reports convergence - the loop is over, extrapolating
        would only perturb the converged amplitudes.
        """

        def predicate(it):
            keep_going = condition(it) if condition is not None else True
            if keep_going:
                self.step()
            return keep_going

        return predicate

    def step(self):
        """Push the current (amplitudes, steps) and extrapolate in place.

        An accelerator that came with a loaded graph has no tensors of its own and
        raises; executing the graph steps it.
        """
        self._acc.step()


#: The name from when DIIS was the only method.
DIISAccelerator = Accelerator


def accelerator_step(accelerator):
    """Take an accelerator's step, or record one as a graph node when a graph is being captured.

    ``accelerator`` is what :func:`accelerate` or :func:`diis` returned. The node is saved with the graph,
    without its history; :func:`accelerators` finds the accelerator of a loaded one.
    """
    _core().accelerator_step(getattr(accelerator, "_acc", accelerator))


#: The name from when DIIS was the only method; it steps an accelerator of any.
diis_step = accelerator_step


def accelerators(graph):
    """The accelerators that nodes of ``graph``, or of its bodies, step.

    This is how to read the diagnostics of a loaded graph's accelerators, or to
    reset them. A loaded one starts with an empty history. They come in the order of
    their nodes, those of one dtype after those of another.
    """
    core = _core()
    return [Accelerator._of(found) for letter in "fdcz" for found in getattr(core, f"_accelerators_{letter}")(graph)]


def add_davidson(graph, label, vectors, images, values, eigenvectors, diagonal=None, left_eigenvectors=None, *, hermitian=True,
                 tolerance=1e-8, max_space=0, max_iterations=100, guess=False, correction=False, allow_unconverged=False):
    """Add a node that finds the lowest eigenpairs of an operator by Davidson's method.

    The operator is whatever ``solve.body`` computes: it reads the trial tensors
    ``vectors`` and overwrites ``images`` with the operator times them::

        solve = cg.add_davidson(g, "roots", [r1, r2], [s1, s2], w, [x1, x2], [d1, d2])
        with cg.capture(solve.body):
            ...
        g.execute()
        print(solve.iterations, solve.residuals)

    A vector may be several tensors, singles and doubles say. ``eigenvectors`` has
    each one's shape and a last axis whose extent is the number of roots, and
    ``values`` is a vector of that length, real for a Hermitian operator. When the
    trial and image tensors have one axis more than a vector, the last one holds
    several vectors, and the body is written for all of them at once.

    ``diagonal`` is the operator's diagonal, which preconditions the solve and
    chooses where it starts. ``guess=True`` starts from what ``eigenvectors``
    hold. ``correction=True`` gives the solve a second body, ``solve.correction``,
    that edits each new direction in ``vectors`` in place: a projection onto a
    symmetry, or a better preconditioner.

    ``max_space`` is how many basis vectors are held at once, the larger of 24
    and 8 per root when it is 0. ``tolerance`` is on each residual's norm.

    ``g.execute()`` raises ``RuntimeError`` when the solve does not converge,
    unless ``allow_unconverged=True``. The best vectors are in the outputs either
    way. The operator has to be Hermitian unless ``hermitian=False``; that is not
    checked.

    With ``hermitian=False`` the roots are the eigenvalues with the smallest real
    parts, ``values`` has the element type of the vectors, and ``max_space`` has to be
    at least ``2 * (roots + 2)``. A real operator can
    have complex eigenvalues; when one is among the roots and the tensors are real,
    ``g.execute()`` raises ``RuntimeError`` and names it. Naming
    ``left_eigenvectors``, shaped as ``eigenvectors``, asks for those too. The product
    with the adjoint goes into a body of its own, over the same tensors::

        solve = cg.add_davidson(g, "roots", [r], [s], w, [x], [d], [l], hermitian=False)
        with cg.capture(solve.body):
            einsums.einsum("ij;j->i", s, A, r)
        with cg.capture(solve.adjoint):
            einsums.einsum("ji;j->i", s, A, r)

    The left vectors are paired with the right ones and scaled so that ``L^H R`` is
    the identity. An adjoint body that does not compute the adjoint raises
    ``RuntimeError`` when the graph runs.
    """
    core = _core()

    def ids(tensors):
        return [core._solve_tensor_id(graph, t) for t in tensors]

    return core._add_davidson(graph, label, ids(vectors), ids(images), core._solve_tensor_id(graph, values), ids(eigenvectors),
                              ids(diagonal or []), ids(left_eigenvectors or []), tolerance, max_space, max_iterations, guess, correction,
                              allow_unconverged, hermitian)


def add_lanczos_exp(graph, label, vectors, images, start, result, factor, *, tolerance=1e-12, max_space=40, max_iterations=1000,
                    several=False, correction=False, allow_unconverged=False):
    """Add a node that applies the exponential of a Hermitian operator: ``result = exp(factor * A) start``.

    ``A`` is whatever ``solve.body`` computes, reading ``vectors`` and overwriting
    ``images``, as for :func:`add_davidson`. A step ``dt`` of time propagation::

        step = cg.add_lanczos_exp(g, "step", [r], [Hr], [c], [c], -1j * dt)
        with cg.capture(step.body):
            einsums.einsum("ij;j->i", Hr, H, r)

    ``result`` may be ``start``, which then advances in place each time the graph
    runs. A complex ``factor`` needs complex tensors. It is fixed when the node is
    added.

    With ``several=True`` the last axis of every tensor counts separate vectors,
    and one run of the body serves all of them.

    ``tolerance`` is on the error relative to the result, and ``solve.residuals``
    are the estimates. When ``max_space`` basis vectors do not reach over the whole
    factor, it is applied in parts, ``solve.iterations`` of them. A solve that needs
    more than ``max_iterations`` raises ``RuntimeError`` unless
    ``allow_unconverged=True``. ``correction=True`` gives a second body,
    ``solve.correction``, applied to the start and to every product.
    """
    core = _core()
    ids = [[core._solve_tensor_id(graph, t) for t in group] for group in (vectors, images, start, result)]
    return core._add_lanczos(graph, label, True, *ids, complex(factor), tolerance, max_space, max_iterations, several, False, correction,
                             allow_unconverged)


def add_lanczos(graph, label, vectors, images, start, alphas, betas, *, orthogonalize=False, several=False, correction=False):
    """Add a node that computes the Lanczos coefficients of a Hermitian operator, grown from ``start``.

    ``alphas`` and ``betas`` are real vectors whose length is the number of steps.
    ``alphas`` is the diagonal of a tridiagonal matrix, ``betas[1:]`` its
    off-diagonal, and ``betas[0]`` the norm of the start. They hold the start's
    spectrum::

        a, b = np.array(alphas), np.array(betas)
        energies, s = np.linalg.eigh(np.diag(a) + np.diag(b[1:], 1) + np.diag(b[1:], -1))
        weights = b[0] ** 2 * s[0] ** 2

    When the space is exhausted early the rest is zero, and adds only zero weights.

    Only two basis vectors are held. Round-off then lets a converged energy appear
    more than once, sharing its weight. ``orthogonalize=True`` prevents that and
    holds them all. ``several`` and ``correction`` are as for
    :func:`add_lanczos_exp`, with a second axis on ``alphas`` and ``betas`` that
    counts the vectors.
    """
    core = _core()
    ids = [[core._solve_tensor_id(graph, t) for t in group] for group in (vectors, images, start, (alphas, betas))]
    return core._add_lanczos(graph, label, False, *ids, 0j, 0.0, 0, 1, several, orthogonalize, correction, False)


def _add_linear(graph, label, gmres, groups, tolerance, max_space, max_iterations, guess, several, correction, allow_unconverged):
    core = _core()
    ids = [[core._solve_tensor_id(graph, t) for t in group or []] for group in groups]
    return core._add_linear(graph, label, gmres, *ids, tolerance, max_space, max_iterations, guess, several, correction,
                            allow_unconverged)


def add_cg(graph, label, vectors, images, rhs, solution, diagonal=None, *, tolerance=1e-10, max_iterations=1000, guess=False,
           several=False, correction=False, allow_unconverged=False):
    """Add a node that solves ``A x = b`` for a Hermitian positive definite ``A`` by conjugate gradients.

    ``A`` is whatever ``solve.body`` computes, reading ``vectors`` and overwriting
    ``images``, as for :func:`add_davidson`::

        solve = cg.add_cg(g, "response", [r], [Ar], [b], [x], [d])
        with cg.capture(solve.body):
            einsums.einsum("ij;j->i", Ar, A, r)

    ``tolerance`` is on the residual relative to the right-hand side, and
    ``solve.residuals`` are the true ones. ``diagonal`` preconditions. A better
    preconditioner goes into ``solve.correction``, with ``correction=True``: it
    replaces the residual in ``vectors`` by an approximate solution for it, and has
    to be linear, Hermitian and positive definite.

    ``guess=True`` starts from what ``solution`` holds. With ``several=True`` the last
    axis of every tensor but the diagonal counts right-hand sides, and one run of the
    body serves all of them.

    ``g.execute()`` raises ``RuntimeError`` when the solve does not converge, unless
    ``allow_unconverged=True``, and when ``A`` turns out not to be positive definite.
    """
    return _add_linear(graph, label, False, (vectors, images, rhs, solution, diagonal), tolerance, 0, max_iterations, guess, several,
                       correction, allow_unconverged)


def add_gmres(graph, label, vectors, images, rhs, solution, diagonal=None, *, tolerance=1e-10, max_space=30, max_iterations=1000,
              guess=False, several=False, correction=False, allow_unconverged=False):
    """Add a node that solves ``A x = b`` for any ``A`` by restarted GMRES.

    As :func:`add_cg`, without a condition on ``A``. ``max_space`` basis vectors are
    held for each right-hand side, and the method restarts when they are used up.
    The preconditioner in ``solve.correction`` has to be linear.

    For one short cycle whose result is taken as it is, inside a Newton step for
    example, set ``max_iterations`` to its length and ``allow_unconverged=True``.
    """
    return _add_linear(graph, label, True, (vectors, images, rhs, solution, diagonal), tolerance, max_space, max_iterations, guess,
                       several, correction, allow_unconverged)


def accelerate(pairs, method="diis", k=None, rcond=None, *, start=1, evict="oldest", restart=None, beta=0.0, weights=None, carry=None,
               history="memory", buffer=None):
    """Accelerate a graph loop's fixed-point iteration.

    ``pairs`` is a list of ``(amplitude, step)`` tensor pairs the loop body
    updates as ``amplitude += step`` each replay. Returns an
    :class:`Accelerator` whose :meth:`~Accelerator.wrap` produces the loop
    predicate::

        acc = cg.accelerate([(t1, rd1), (t2, rd2)], method="crop")
        body = g.add_loop("ccsd_iter", 100, acc.wrap(converged))
        with cg.capture(body):
            ...  # residuals; rd = r/D; t += rd

    ``method`` is ``"diis"``, Pulay's, or ``"crop"``, the conjugate residual
    method with optimal trial vectors. Both replace the amplitudes with the
    combination of the snapshots held whose error is smallest. CROP then keeps
    that combination in place of the newest snapshot, so a short history goes
    further.

    ``k`` is the most snapshots to hold, the newest included, and with that the
    memory: each is a copy of every amplitude and step. It is 8 for DIIS and 3 for
    CROP unless given.

    ``rcond`` turns on the conditioning guard, which is off by default. A
    history whose error vectors are nearly dependent gives large coefficients
    that cancel; with ``rcond`` set, the oldest snapshot is dropped while the
    history measures below it. The measure runs from 1, independent, to 0,
    dependent, and ``acc.diagnostics.rcond`` reports it whether or not the
    guard is on.

    The rest are off by default too:

    ``start`` is the first step that extrapolates, counting from 0. The steps
    before it only collect snapshots.

    ``evict`` is what a full history lets go for the newest snapshot:
    ``"oldest"``, or ``"largest_error"``.

    ``restart`` starts the history over, from the newest snapshot, when the
    error norm is more than ``restart`` times the smallest one since the
    history was last started.

    ``beta`` adds that fraction of the extrapolated step to the extrapolated
    amplitudes, which is Anderson's mixing. The amplitudes already hold their
    step, so a negative ``beta`` damps: ``beta = alpha - 1`` takes ``alpha`` of
    the step. With ``k=1`` there is no extrapolation and that is all the
    accelerator does, which is plain damping.

    ``weights``, one for each pair, says how much each pair's step counts in
    the error norm that is minimized, as the square of a scale factor would.
    Every pair counts as 1 by default. Spin-adapted amplitudes need weights for
    their norm to be the spin-orbital one.

    ``carry`` is a list of further ``(amplitude, step)`` pairs, which are
    extrapolated with the coefficients the others fixed but have no say in
    them. Their steps are not kept, so a large tensor takes half the history
    it would in ``pairs``; with a nonzero ``beta`` they are kept after all.

    ``history="disk"`` keeps the snapshots in a scratch file instead of in memory
    and reads them through a buffer of at most ``buffer``, in bytes or as a size
    such as ``"512MB"``; it is 256 MB unless given. The buffer's size does not change
    the result, which is not bitwise the one a history in memory gives. The file is
    in the ``--einsums:scratch-dir`` directory and holds ``k`` copies of every
    amplitude and step. It is deleted with the accelerator, or by
    :meth:`~Accelerator.reset`, and is no checkpoint. Every pair must be dense.

    A pair is two dense runtime tensors or two tiled ones, and one accelerator may
    hold both kinds. Every tensor must have the same dtype, or ``TypeError`` is
    raised.
    """
    return Accelerator(pairs, k, rcond, method=method, start=start, evict=evict, restart=restart, beta=beta, weights=weights, carry=carry,
                       history=history, buffer=buffer)


def diis(pairs, k=8, rcond=None, *, start=1, evict="oldest", restart=None, beta=0.0, weights=None, carry=None,
         history="memory", buffer=None):
    """DIIS-accelerate a graph loop's fixed-point iteration.

    Short for :func:`accelerate` with ``method="diis"``, whose options these are::

        acc = cg.diis([(t1, rd1), (t2, rd2)])
        body = g.add_loop("ccsd_iter", 100, acc.wrap(converged))
        with cg.capture(body):
            ...  # residuals; rd = r/D; t += rd
    """
    return accelerate(pairs, "diis", k, rcond, start=start, evict=evict, restart=restart, beta=beta, weights=weights, carry=carry,
                      history=history, buffer=buffer)


@_contextlib.contextmanager
def capture(graph):
    """Context manager wrapping CaptureContext::begin_capture / end_capture.

    Usage::

        import einsums
        import einsums.graph as cg

        g = cg.Graph("my_workflow")
        with cg.capture(g):
            einsums.linalg.gemm(1.0, A, B, 0.0, C)

        g.execute()
    """
    ctx = _core().CaptureContext.current()
    ctx.begin_capture(graph)
    _capture_graph_stack.append(graph)
    try:
        yield graph
    finally:
        _capture_graph_stack.pop()
        ctx.end_capture()
