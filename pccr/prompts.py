"""Fixed prompt templates (Prompts 1-5 of the paper).

The wording follows the paper. Two implementation details were added because the
answers are parsed by code: an explicit "return only ..." instruction, and in Prompt 1 the
request to copy the attribute phrases verbatim so that T_c can be built by phrase
replacement.
"""

# Prompt 1: Semantic Verification (PCHC, Sec. 3.1.1). Text-only.
SEMANTIC_VERIFICATION = (
    "Task: Compare two pedestrian captions on a specific body part and determine whether "
    "they describe different attributes.\n"
    "Input: Caption A: {caption_a}; Caption B: {caption_b}; Body Part: {part}.\n"
    "Constraint: Focus only on the specified body part. Use NS (Not Specified) if the part "
    "is not mentioned. Copy each attribute phrase exactly as it appears in its caption.\n"
    "Response: return only a JSON object of the form "
    '{{"different": "yes" or "no", "attr_a": "<phrase from Caption A or NS>", '
    '"attr_b": "<phrase from Caption B or NS>"}}'
)

# Prompt 2: Counterfactual Image Editing (PCHC, Sec. 3.1.1). Positive prompt built from the
# target attribute alpha_b, negative prompt from the source attribute alpha_a; the SCHP mask
# of the selected part restricts the edit.
EDIT_POSITIVE = (
    "Change only the {part} of the person to {attr_b}. Keep the identity, pose, the other "
    "clothes and the background unchanged."
)
EDIT_NEGATIVE = "{attr_a}"

# Prompt 3: Image-Guided Query Refinement (CRRM, IGQR, Sec. 3.2.2). One image.
QUERY_REFINEMENT = (
    "Original Query: {query}\n"
    "Task: Generate an enhanced person description preserving query semantics while "
    "supplementing missing person-centric appearance details, such as hair, clothing "
    "color/style, and accessories, using the person in the image.\n"
    "Constraint: Do not include scene-dependent, action-related, or relational descriptions.\n"
    "Response: return only the enhanced query (person-centric description only), as one paragraph."
)

# Prompt 4: Attribute Extraction (CRRM, SCS, Sec. 3.2.2). Text-only.
ATTRIBUTE_EXTRACTION = (
    "Task: Extract all visually verifiable, person-centric appearance attributes. Each "
    "attribute should be an observable cue, e.g., short black hair or red shirt. Discard "
    "non-visual, action, scene, or relational phrases.\n"
    "Input: Description: {query}.\n"
    "Format: Output a JSON list of attribute strings, and nothing else."
)

# Prompt 5: Attribute Verification (CRRM, SCS, Sec. 3.2.2). One image.
ATTRIBUTE_VERIFICATION = (
    "Attribute: {attribute}\n"
    "Task: Does this person exhibit the above attribute? Rate consistency from 0.0 to 1.0, "
    "where 1.0 means clearly present.\n"
    "Format: Output only the score."
)


def semantic_verification(caption_a, caption_b, part):
    return SEMANTIC_VERIFICATION.format(caption_a=caption_a, caption_b=caption_b, part=part)


def edit_prompts(part, attr_a, attr_b):
    return EDIT_POSITIVE.format(part=part, attr_b=attr_b), EDIT_NEGATIVE.format(attr_a=attr_a)


def query_refinement(query):
    return QUERY_REFINEMENT.format(query=query)


def attribute_extraction(query):
    return ATTRIBUTE_EXTRACTION.format(query=query)


def attribute_verification(attribute):
    return ATTRIBUTE_VERIFICATION.format(attribute=attribute)
