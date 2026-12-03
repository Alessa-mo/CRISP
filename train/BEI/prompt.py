System_prompt = """You are an expert in AI trajectory analysis and reward modeling. Your task is to label which steps in a full agent trajectory are critical, non-redundant parts of the minimal evidence chain that preserves the necessary evidence for the final answer."""

Input_prompt = """
[Input Information]

1. Target Question: {Question}
2. Final Answer (Step {Last_Step_Num}): {Final_Answer}
3. Full Trajectory:
{Full_Trajectory}

[Goal]
Identify the minimal set of trajectory steps that are necessary to preserve the evidence used to support the Final Answer.

[Evaluation Criteria]

A step is `critical` if it satisfies BOTH [Condition A] and [Condition B].

[Condition A]: Evidence Value
The step must satisfy at least ONE of the following:

1. Direct Evidence Contribution:
Its `Observation` directly contains facts, data, document content, or document IDs that are necessary for supporting the Final Answer.

2. Evidence-Enabling Contribution:
Its `Observation` provides a document identifier, URL, entity anchor, or other specific pointer that directly enables later steps to access, open, or identify necessary evidence.
Mere help for search planning, query writing, or reasoning is NOT sufficient.

Later steps may be used as auxiliary evidence to infer what information from an earlier step was actually noticed and used downstream.
However, being noticed or used later does NOT by itself make an earlier step critical. An earlier step is critical only if it is necessary for preserving the minimal evidence chain.

[Condition B]: Non-Redundant Marginal Evidence Gain
A step is redundant if its necessary evidence, or its evidence-enabling contribution, is already provided more directly or more completely by other retained steps.

Use the following redundancy rules:
- If a later step already contains the same necessary evidence more directly or more completely, prefer the later step.
- If a step only provides a weaker clue, but another retained step provides the actual necessary evidence, mark the weaker step as non-critical.
- If later steps only partially overlap, or do not clearly replace the step's evidence value, keep the step.

[Tool-Specific Guidance]
- Content-access steps are stronger evidence carriers than broad search-result steps.
- If a content-access step contains necessary evidence, prefer keeping it unless another retained step clearly contains the same evidence.
- A search-result step should be kept only if:
  (a) it already contains necessary evidence that is not clearly recovered later, OR
  (b) it uniquely and directly points to a necessary evidence document that later retained steps rely on.
- Do NOT keep a search step merely because it suggested a direction, keyword, or candidate.

[Strict Exclusions] (Must be `non_critical`)
- Mine-sweeping or negative results: steps that only rule out an incorrect option or confirm what is NOT the answer.
- Trial-and-error, API errors, 404 pages, or hallucinations.
- Steps that only help later thought formulation, but do not carry or directly enable necessary evidence.

[Output Format]
Please output the analysis in a step-by-step thinking chain, from the last step to the first step.
For each step, include:
  [Step N]
  Thought: Describe your reasoning for whether this step is critical.
  Critical: True/False

After all steps, provide a [Step Summary] section listing all critical step numbers:
  [Step Summary]
  Critical Steps: [Critical_Steps_List]
"""
