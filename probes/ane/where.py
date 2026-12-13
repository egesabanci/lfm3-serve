"""Which device does Core ML pick for each operation?"""
import sys, collections, coremltools as ct
from coremltools.models.compute_plan import MLComputePlan
for p in sys.argv[1:]:
    c = ct.models.utils.compile_model(p); plan = MLComputePlan.load_from_path(c, compute_units=ct.ComputeUnit.CPU_AND_NE); r = collections.Counter()
    for op in plan.model_structure.program.functions["main"].block.operations:
        u = plan.get_compute_device_usage_for_mlprogram_operation(op)
        if u: r[op.operator_name.split(".")[-1], type(u.preferred_compute_device).__name__.replace("ML", "").replace("ComputeDevice", ""), "NE possible" if any("Neural" in type(d).__name__ for d in u.supported_compute_devices) else "NE impossible"] += 1
    print(p.split("/")[-1], dict(r))
