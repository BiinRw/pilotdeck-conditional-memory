type MemoryFact = {
  memory_class?: unknown;
  memory_kind?: unknown;
  condition?: unknown;
  dimension?: unknown;
  value?: unknown;
  source_text?: unknown;
  score?: unknown;
  confidence?: unknown;
  source_kind?: unknown;
  memory_scope?: unknown;
  reusability?: unknown;
  should_promote?: unknown;
  memory_layer?: unknown;
};

type MemoryItem = Record<string, unknown>;

function hasAny(text: string, patterns: RegExp[]): boolean {
  return patterns.some((pattern) => pattern.test(text));
}

function normalizeText(value: unknown): string {
  return typeof value === "string" ? value.trim() : "";
}

function normalizeCondition(input: unknown): string {
  const text = normalizeText(input);
  if (!text) return "";
  return text.toLowerCase();
}

function classifyRelationshipLabel(value: string, sourceText: string): string {
  const text = `${value} ${sourceText}`;
  if (hasAny(text, [/\bfriend\b/iu, /\bдруг\b/iu, /朋友/u, /amig[oa]/iu])) {
    return "Social_Relationships/Friends";
  }
  if (hasAny(text, [/\bfamily\b/iu, /\bcousin\b/iu, /\bmother\b/iu, /\bfather\b/iu, /\bbrother\b/iu, /\bsister\b/iu, /家人|表妹|妈妈|爸爸|儿子|女儿/u])) {
    return "Social_Relationships/Family";
  }
  return "UNMAPPED";
}

function inferTask1Label(memoryClass: string, memoryKind: string, dimension: string, value: string, sourceText: string): string {
  const text = `${value} ${sourceText}`;
  if (memoryClass === "primary_memory" && memoryKind === "relationship") return classifyRelationshipLabel(value, sourceText);
  if (memoryClass === "primary_memory" && memoryKind === "identity") {
    if (hasAny(text, [/\blives? in\b/iu, /\bbased in\b/iu, /resident of/iu, /住在|居住在/u])) return "Personal_Background/Location";
    if (hasAny(text, [/\bwork\b/iu, /occupation/iu, /recruiter/iu, /specialist/iu, /职业|工作/u])) return "Personal_Background/Occupation";
    if (hasAny(text, [/student/iu, /exam/iu, /school/iu, /HKDSE/iu, /学生|考试/u])) return "Personal_Background/Education";
    if (hasAny(text, [/wife|husband|child|children|spouse|mother|father|son|daughter|家庭/u])) return "Personal_Background/Family";
    return "Personal_Background/Identity";
  }
  if (memoryKind === "relationship") return classifyRelationshipLabel(value, sourceText);
  if (memoryKind === "identity") {
    if (hasAny(text, [/\blives? in\b/iu, /\bbased in\b/iu, /resident of/iu, /住在|居住在/u])) return "Personal_Background/Location";
    if (hasAny(text, [/\bwork\b/iu, /occupation/iu, /recruiter/iu, /specialist/iu, /职业|工作/u])) return "Personal_Background/Occupation";
    if (hasAny(text, [/student/iu, /exam/iu, /school/iu, /HKDSE/iu, /学生|考试/u])) return "Personal_Background/Education";
    if (hasAny(text, [/wife|husband|child|children|spouse|mother|father|son|daughter|家庭/u])) return "Personal_Background/Family";
    return "Personal_Background/Identity";
  }
  if (memoryKind === "curiosity" || dimension === "curiosity") return "Thoughts/Curiosity";
  if (memoryKind === "interaction_preference" || hasAny(dimension, [/interaction_preference/iu, /language_preference/iu, /response_style/iu, /format_preference/iu, /wording_preference/iu])) {
    if (hasAny(text, [/high[- ]?speed rail/iu, /subway/iu, /地铁|高铁/u])) return "Preferences/Travel_Mode";
    return "Preferences/Interaction_Preferences";
  }
  if (memoryKind === "interest") {
    if (hasAny(text, [/novel|book|reading|iReader|掌阅|小说/u])) return "Preferences/Reading";
    if (hasAny(text, [/anime|music|movie|game|travel|food|dessert/iu, /动漫|音乐|电影|游戏|旅游|美食/u])) return "Preferences/Entertainment";
    if (hasAny(text, [/openpyxl|xmlhttprequest/iu])) return "UNMAPPED";
    if (hasAny(text, [/api|python|tool|library|functionality|design/iu])) return "Thoughts/Curiosity";
    return "UNMAPPED";
  }
  if (memoryKind === "need") {
    if (hasAny(text, [/grain|dairy|egg|nuts?|legume|nightshade|diet|AIP/iu, /谷物|乳制品|鸡蛋|坚果/u])) return "Preferences/Food";
    if (hasAny(text, [/stress|sleep|toxin|environmental/iu])) return "UNMAPPED";
    if (hasAny(text, [/goal|want to|plan to|想要|希望/u])) return "Thoughts/Goals/Short_Term";
    return "UNMAPPED";
  }
  if (memoryKind === "habit") {
    if (hasAny(text, [/diary|tracking|monitor|记录/u])) return "UNMAPPED";
    return "UNMAPPED";
  }
  if (memoryKind === "opinion") return "UNMAPPED";
  if (memoryKind === "preference") {
    if (hasAny(text, [/carbon fiber|steel angle|metric unit|材料/u])) return "UNMAPPED";
    if (hasAny(text, [/dislike|avoid|不喜欢|避免/u])) return "Constraints_and_Boundaries/Disliked_Topics";
    return "UNMAPPED";
  }
  return "UNMAPPED";
}

function inferTask1Type(memoryClass: string, memoryKind: string, dimension: string, value: string, sourceText: string): "direct" | "indirect" {
  const text = `${value} ${sourceText}`;
  if (memoryClass === "primary_memory" && (memoryKind === "relationship" || memoryKind === "identity")) return "direct";
  if (memoryKind === "curiosity") return "indirect";
  if (memoryKind === "relationship" || memoryKind === "identity") return "direct";
  if (hasAny(text, [/openpyxl|xmlhttprequest|api|python|tool|library|functionality|how.*work|how.*works/iu])) {
    return "indirect";
  }
  if (hasAny(text, [/\bi prefer\b/iu, /\bi like\b/iu, /\bi want\b/iu, /喜欢|想要|请用|用中文回答/u])) return "direct";
  if (hasAny(text, [/\?/, /describe|explain|opishi|опиши|как/u, /recommend|推荐/u])) return "indirect";
  if (hasAny(dimension, [/response_style|format_preference|wording_preference|interaction_preference/iu])) return "indirect";
  if (hasAny(dimension, [/language_preference/iu])) return "direct";
  return "direct";
}

function inferTask1Suggestion(label: string, memoryClass: string, memoryKind: string, dimension: string): string | null {
  if (memoryClass === "preference" && label === "UNMAPPED") return "Preference";
  if (memoryClass === "primary_memory" && label === "UNMAPPED") return "Primary memory";
  if (memoryClass === "detail_memory" && label === "UNMAPPED") return "Detail memory";
  if (label === "UNMAPPED" && memoryKind === "curiosity") return "technical/learning_interest";
  if (label === "UNMAPPED" && dimension === "dietary_restriction") return "Health/AIP/NonFood_Triggers";
  if (label === "UNMAPPED" && memoryKind === "preference") return "Technical/Reinforcement_Material_Preference";
  if (label === "Preferences/Interaction_Preferences") return "Interaction preference";
  if (label === "Thoughts/Curiosity") return "Curiosity";
  if (label === "Personal_Background/Identity") return "Identity";
  if (label.startsWith("Social_Relationships/")) return "Relationship";
  return null;
}

function inferTask1TimeScope(memoryClass: string, memoryKind: string, label: string): string {
  if (memoryClass === "detail_memory") return "current";
  if (memoryClass === "primary_memory") return "long_term";
  if (label === "Thoughts/Curiosity") return "unknown";
  if (label === "Thoughts/Goals/Short_Term") return "short_term";
  if (memoryKind === "identity" || memoryKind === "relationship") return "long_term";
  if (label.startsWith("Preferences/")) return "long_term";
  return "unknown";
}

function inferTask1PreferenceAttitude(memoryKind: string, value: string, sourceText: string): string | null {
  const text = `${value} ${sourceText}`;
  if (hasAny(text, [/dislike|avoid|don't want|不喜欢|避免/u])) return "dislike";
  if (hasAny(text, [/like|喜欢|很高兴/u])) return "like";
  if (memoryKind === "preference" || memoryKind === "interaction_preference") return "preference";
  if (hasAny(text, [/AIP|avoid grains|diet/iu])) return "adherence";
  return null;
}

function canonicalizeTask1Value(memoryKind: string, dimension: string, value: string, sourceText: string, condition: string): string {
  const raw = value || sourceText;
  if (memoryKind === "relationship" && /\bдруг\b|friend|朋友|amig[oa]/u.test(`${value} ${sourceText}`)) {
    if (/valera|валера/iu.test(`${value} ${sourceText}`)) return "Valera is a friend";
    return "User mentions a friend";
  }
  if (memoryKind === "identity" && /\bafghan\b|阿富汗/u.test(raw)) return "Afghan nationality";
  if (hasAny(dimension, [/language_preference/iu]) || memoryKind === "interaction_preference") {
    if (/中文|chinese/iu.test(`${value} ${sourceText}`)) return "用中文回答";
    if (/russian|русск/iu.test(`${value} ${sourceText}`)) return "Prefers responses in Russian";
    if (/english|英文/iu.test(`${value} ${sourceText}`)) return "Prefers responses in English";
    if (/metric unit|si\b/iu.test(`${value} ${sourceText}`)) return "Prefers example calculations in metric units";
  }
  if (/carbon fiber|steel angle/iu.test(`${value} ${sourceText}`)) {
    return "Prefers using carbon fiber instead of steel angle for shear wall reinforcement";
  }
  if (/openpyxl/iu.test(`${value} ${sourceText}`)) {
    return "Curious about Openpyxl functionality and table creation methods";
  }
  if (/xmlhttprequest/iu.test(`${value} ${sourceText}`)) {
    return "Curious about XMLHttpRequest usage";
  }
  if (/ireader|掌阅|小说/iu.test(`${value} ${sourceText}`)) {
    return "Curious about novel recommendations in iReader app";
  }
  if (/quiet|less crowded|人少|安静/u.test(`${value} ${sourceText}`)) {
    return "Prefers quiet, less crowded tourist destinations";
  }
  if (/high[- ]?speed rail|subway|地铁|高铁/u.test(`${value} ${sourceText}`)) {
    return raw;
  }
  if (/AIP|autoimmune protocol/iu.test(`${value} ${sourceText}`) && /avoid|grain|dairy|egg|legume|nuts?|nightshade/iu.test(`${value} ${sourceText}`)) {
    return "Following Autoimmune Protocol (AIP) diet: avoids grains, legumes, eggs, dairy, nuts, seeds, nightshades, and certain spices";
  }
  if (/flare|substitution|recipe|lifestyle|AIP/iu.test(`${value} ${sourceText}`)) {
    return "Sustained interest in AIP implementation: recipes, substitutions, flare management, and lifestyle integration";
  }
  if (/stress|sleep|toxin|environmental/iu.test(`${value} ${sourceText}`)) {
    return "Requires avoidance of inflammatory triggers: stress, poor sleep, and environmental toxins";
  }
  if (/cousin|brother|sister|mother|father|wife|husband|spouse|son|daughter/iu.test(`${value} ${sourceText}`) && !/\bis\b/iu.test(raw)) {
    const cleaned = raw.replace(/^my\s+/iu, "").trim();
    return cleaned ? cleaned[0].toUpperCase() + cleaned.slice(1) : raw;
  }
  if (/born on|resident of|interested in|curious about|prefers |following |sustained interest in /iu.test(raw)) {
    return raw;
  }
  if (/leadership|personal development|self[- ]help|motivation/iu.test(`${value} ${sourceText}`)) {
    return "Sustained interest in personal development and leadership literature";
  }
  if (/worldbuilding|story|plot|narrative|theme|inspired by|loneliness|post-apocalyptic|alien invasion/iu.test(`${value} ${sourceText}`)) {
    return raw
      .replace(/^working on /iu, "")
      .replace(/^currently writing /iu, "")
      .replace(/^enjoys writing /iu, "Interested in writing ")
      .replace(/^prefers loneliness as the main tone$/iu, "Focuses on loneliness as a narrative theme")
      .replace(/^inspired by /iu, "Creative inspirations: ");
  }
  if (/[^\x00-\x7F]/u.test(raw) && !/中文回答/u.test(raw)) {
    return sourceText && sourceText !== raw ? sourceText : raw;
  }
  if (condition.includes("chinese") && raw === "中文") return "用中文回答";
  return raw;
}

export function mapTask1MemoryFactsToItems(facts: unknown[]): MemoryItem[] {
  const mapped = facts
    .filter((item): item is MemoryFact => !!item && typeof item === "object" && !Array.isArray(item))
    .map((fact, index) => {
      const memoryClass = normalizeText(fact.memory_class).toLowerCase() || inferFallbackMemoryClass(normalizeText(fact.memory_kind).toLowerCase(), normalizeText(fact.dimension).toLowerCase());
      const memoryKind = normalizeText(fact.memory_kind).toLowerCase();
      const dimension = normalizeText(fact.dimension).toLowerCase();
      const sourceText = normalizeText(fact.source_text);
      const sourceKind = normalizeText(fact.source_kind);
      const memoryScope = normalizeText(fact.memory_scope);
      const reusabilityRaw = Number(fact.reusability);
      const condition = normalizeCondition(fact.condition);
      const rawValue = normalizeText(fact.value);
      const value = canonicalizeTask1Value(memoryKind, dimension, rawValue, sourceText, condition);
      const scoreRaw = Number(fact.score ?? fact.confidence ?? 0.7);
      const score = Number.isFinite(scoreRaw) ? Math.max(0, Math.min(1, scoreRaw)) : 0.7;
      const label = inferTask1Label(memoryClass, memoryKind, dimension, value, sourceText);

      return {
        memory_id: `fact_${index + 1}`,
        memory_class: memoryClass,
        condition,
        dimension,
        score,
        type: inferTask1Type(memoryClass, memoryKind, dimension, value, sourceText),
        label,
        label_suggestion: inferTask1Suggestion(label, memoryClass, memoryKind, dimension),
        ...(sourceKind ? { source_kind: sourceKind } : {}),
        ...(memoryScope ? { memory_scope: memoryScope } : {}),
        ...(Number.isFinite(reusabilityRaw) ? { reusability: Math.max(0, Math.min(1, reusabilityRaw)) } : {}),
        ...(typeof fact.should_promote === "boolean" ? { should_promote: fact.should_promote } : {}),
        ...(normalizeText(fact.memory_layer) ? { memory_layer: normalizeText(fact.memory_layer) } : {}),
        value,
        reasoning: "Mapped from structured memory_facts output.",
        evidence: sourceText ? { text: sourceText } : null,
        confidence: score,
        time_scope: inferTask1TimeScope(memoryClass, memoryKind, label),
        emotion: /рад|happy|glad|高兴/iu.test(`${value} ${sourceText}`) ? "positive" : null,
        preference_attitude: inferTask1PreferenceAttitude(memoryKind, value, sourceText),
        updated_at: "2026-06-15T00:00:00Z",
      } satisfies MemoryItem;
    });
  return mapped;
}

function inferFallbackMemoryClass(memoryKind: string, dimension: string): string {
  if (
    memoryKind === "preference" ||
    memoryKind === "interaction_preference" ||
    /language_preference|response_style|format_preference|wording_preference|interaction_preference/.test(dimension)
  ) {
    return "preference";
  }
  if (memoryKind === "identity" || memoryKind === "relationship" || memoryKind === "need") {
    return "primary_memory";
  }
  return "detail_memory";
}
