# Samsung Dispatch MoE Runtime Proposal

## 1. Motivation

Samsung dispatch today is a static NPU execution path: a model is loaded, tensor buffers are attached, buffers are committed, and the model is executed as a single unit. That works well for dense fixed-shape networks, but Mixture-of-Experts (MoE) models stress the runtime in three ways:

- Expert routing is dynamic and produces variable token counts.
- Irregular ops such as top-k, scatter, and gather are a poor fit for a strictly static NPU path.
- Launching many small expert kernels increases dispatch and synchronization overhead.

For long-context workloads such as Gemma4-style prefill, the runtime should keep the static dense expert math on NPU while preserving CPU/GPU fallback for dynamic control flow.

## 2. Methods

The Samsung runtime can adapt the NPUMoE ideas without changing the compiler stack first.

### 2.1 Static expert tiers

Map variable expert token counts into a small number of fixed runtime tiers. The runtime chooses a tier after routing and pads or slices expert token batches to fit a precompiled static shape.

Why this fits Samsung:

- The current Samsung path already expects static tensor buffer requirements.
- The current invocation path rejects dynamic shapes and strides.
- Tiering can be added as a runtime policy above ENN.

### 2.2 Grouped expert execution

Batch multiple expert invocations into a single scheduling unit whenever they share the same tier, weight layout, and buffer requirements.

Why this fits Samsung:

- Samsung already commits a model once and executes it repeatedly.
- The runtime can reduce overhead by reusing committed models and by grouping calls before `EnnExecuteModel`.

### 2.3 Load-aware expert residency

Track expert popularity and keep hot experts resident in the runtime cache. Use the existing weight buffer cache as the starting point, but extend it from reference counting to hotness-aware pinning and eviction.

Why this fits Samsung:

- Samsung already has a global weight buffer manager.
- ENN models and weight buffers can be reused across repeated prefill steps.
- This reduces load/unload churn for recurring experts.

### 2.4 Router offload split

Keep router and irregular ops on CPU or GPU, and offload only dense expert compute to Samsung NPU execution.

Suggested split:

- CPU/GPU: gate computation, top-k, token routing, scatter/gather, reshaping of routed token sets.
- Samsung ENN: expert FFNs, batched matmul, layer-norm-like dense blocks, and other static expert kernels.

## 3. Pseudo-Implementation

The sketch below shows the runtime layers that would sit above the existing Samsung dispatch path.

```text
struct ExpertKey {
  string expert_name;
  int tier_id;
  int soc_model_id;
};

struct ExpertPlan {
  ExpertKey key;
  int routed_token_count;
  int padded_token_count;
  bool run_on_npu;
  bool use_cpu_fallback;
};

class ExpertResidencyCache {
 public:
  ExpertHandle* GetOrLoad(const ExpertKey& key);
  void Touch(const ExpertKey& key);
  void EvictColdExperts(size_t max_resident);
};

class MoERuntimeScheduler {
 public:
  vector<ExpertPlan> BuildPlans(const RoutingResult& routing,
                                const ModelProfile& profile) {
    vector<ExpertPlan> plans;

    for each routed_expert in routing.experts {
      int tier = ChooseCapacityTier(routed_expert.token_count, profile);
      plans.push_back({
          .key = {routed_expert.name, tier, profile.soc_model_id},
          .routed_token_count = routed_expert.token_count,
          .padded_token_count = TierCapacity(tier),
          .run_on_npu = IsDenseStaticExpert(routed_expert),
          .use_cpu_fallback = !IsDenseStaticExpert(routed_expert),
      });
    }

    return GroupByTierAndExpert(plans);
  }

  void Execute(const vector<ExpertPlan>& plans,
               ExpertResidencyCache* cache) {
    for each group in plans {
      if (group.use_cpu_fallback) {
        ExecuteOnCpu(group);
        continue;
      }

      ExpertHandle* expert = cache->GetOrLoad(group.key);
      AttachFixedSizeBuffers(expert, group.padded_token_count);
      CommitIfNeeded(expert);
      RunExpertGroup(expert, group);
      cache->Touch(group.key);
    }
  }
};

int ChooseCapacityTier(int token_count, const ModelProfile& profile) {
  if (token_count <= profile.small_threshold) return 0;
  if (token_count <= profile.medium_threshold) return 1;
  return 2;
}

bool IsDenseStaticExpert(const RoutedExpert& expert) {
  return expert.has_fixed_shape && expert.contains_only_dense_ops;
}

vector<ExpertPlan> GroupByTierAndExpert(const vector<ExpertPlan>& plans) {
  // Pack plans that can share the same model, tier, and buffer layout.
  // The backend can then minimize repeated dispatch overhead.
  return stable_group_by(plans, [](const ExpertPlan& p) {
    return tuple(p.key.expert_name, p.key.tier_id, p.key.soc_model_id);
  });
}
```

## Implementation Notes for Samsung Dispatch

- Add a runtime-only MoE policy object next to the existing Samsung options.
- Use scheduling info as a carrier for tier, expert group, or hotness hints.
- Keep the current static `LiteRtTensorBufferRequirements` path for NPU-friendly expert tiers.
- Extend the weight cache so expert buffers are pinned by predicted reuse, not only by current ref count.
- If future ENN or dispatch API support allows it, add a graph-level path for grouped expert launches.

## Expected Benefit

This design should reduce host overhead during long-context prefill by:

- moving dense expert math onto Samsung NPU,
- avoiding repeated model reloads,
- reducing dispatch count via grouped execution,
- and keeping dynamic MoE control flow off the NPU.
