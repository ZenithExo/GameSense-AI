export type GameId = 'wuwa' | 'zzz' | 'hsr' | 'gi';

export type ViewMode = 'characters' | 'tierlist' | 'detail';

export interface GameMeta {
  id: GameId;
  name: string;
  short_name: string;
  accent_color: string;
  weapon_label: string;
  gear_label: string;
  element_label: string;
  description: string;
  character_count: number;
}

export interface WeaponOption {
  name: string;
  tier?: string;
  note?: string;
  icon_url?: string;
}

export interface GearOption {
  name: string;
  pieces?: string;
  note?: string;
  icon_url?: string;
}

export interface DupeNode {
  node: string;
  name: string;
  effect: string;
}

export interface DupeRecommendation {
  node: string;
  name: string;
  priority: string;
  reason: string;
}

export interface CharacterBuild {
  bis_weapons?: WeaponOption[];
  f2p_weapons?: WeaponOption[];
  gear_sets?: GearOption[];
  planar_sets?: GearOption[];
  main_stats?: Record<string, string>;
  substats?: string[];
  endgame_targets?: Record<string, string>;
  skill_priority?: { skill: string; priority: string; note?: string }[];
  rotation?: string;
  dupes?: DupeNode[];
  dupe_recommendations?: DupeRecommendation[];
  notes?: string;
}

export interface TeamComp {
  name: string;
  members: string[];
  role_notes?: string;
}

export interface CharacterSkill {
  name: string;
  type?: string;
  description?: string;
}

export interface CharacterSummary {
  id: string;
  game_id: GameId;
  name: string;
  tier: string;
  rarity: number;
  element: string;
  weapon_type: string;
  role: string;
  avatar_url: string;
}

export interface CharacterDetail extends CharacterSummary {
  stats: Record<string, string | number>;
  skills: CharacterSkill[];
  build: CharacterBuild;
  teams: TeamComp[];
}

export interface ScanMatch {
  character: CharacterDetail;
  game_id: GameId;
  confidence: number;
  raw_similarity: number;
  cnn_similarity?: number;
  cv_similarity?: number;
}

export interface ScanModelInfo {
  backbone: string;
  image_processing: string;
  fusion: string;
  indexed_views: number;
  inference_ms: number;
}

export interface ScanResponse {
  detected_game: GameId;
  matched_character: CharacterDetail | null;
  confidence: number;
  top_5_matches: ScanMatch[];
  upgrade_advice?: string;
  ocr_info?: {
    raw_lines: string[];
    matched_char_ids: string[];
    stats: Record<string, number>;
    has_build_text?: boolean;
  };
  model_info?: ScanModelInfo;
}

export interface NlpAnalysis {
  input_text: string;
  predicted_game: GameId;
  game_confidence: number;
  game_probabilities: Record<string, number>;
  predicted_intent: string;
  intent_confidence: number;
  intent_probabilities: Record<string, number>;
  char_rnn_generation: string;
  model_metrics: {
    game_bilstm_train_acc: number;
    intent_lstm_rnn_train_acc: number;
    corpus_documents: number;
    char_vocab_size: number;
    architecture: string;
  };
}

export interface AssistantResponse {
  answer: string;
  character: CharacterDetail | null;
  game_id: GameId | null;
  source: 'gemini' | 'structured';
  nlp_analysis?: NlpAnalysis | null;
}
