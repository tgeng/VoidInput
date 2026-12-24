import type {
  ActivationMode,
  AppScopeKey,
  BackendHealthStatus,
  CorrectionLogEntry,
  RescoreRequest,
  RescoreResponse,
  VoidInputSettings,
} from './types';

export type RuntimeMessage =
  | { type: 'RESCORE_CLAUSE'; payload: RescoreRequest }
  | { type: 'CANCEL_RESCORE'; payload?: { clauseId?: string } }
  | { type: 'LOG_CORRECTION'; payload: CorrectionLogEntry }
  | {
      type: 'GET_BACKEND_STATUS';
      payload?: {
        ollamaUrl?: string;
        ollamaModel?: string;
        openjevUrl?: string;
        openjevModel?: string;
      };
    }
  | { type: 'GET_TAB_IME_STATE' }
  | { type: 'TOGGLE_TAB_IME_STATE'; payload?: { active?: boolean } }
  | { type: 'SETTINGS_UPDATED'; payload: VoidInputSettings }
  | { type: 'GET_DEBUG_LOG' };

export interface TabImeStateSnapshot {
  scopeKey: AppScopeKey;
  mode: ActivationMode;
  active: boolean;
  isPwa: boolean;
  pageTitle: string;
  hotwordCount: number;
  lastBackend?: string;
  lastLatencyMs?: number;
}

export interface DebugLogSnapshot {
  version: string;
  scopeKey: AppScopeKey;
  editorTag: string;
  isContentEditable: boolean;
  active: boolean;
  events: string[];
}

export type RuntimeResponseMap = {
  RESCORE_CLAUSE: RescoreResponse;
  CANCEL_RESCORE: { ok: boolean };
  LOG_CORRECTION: { ok: boolean };
  GET_BACKEND_STATUS: BackendHealthStatus;
  GET_TAB_IME_STATE: TabImeStateSnapshot;
  TOGGLE_TAB_IME_STATE: TabImeStateSnapshot;
  SETTINGS_UPDATED: { ok: boolean };
  GET_DEBUG_LOG: DebugLogSnapshot;
};
