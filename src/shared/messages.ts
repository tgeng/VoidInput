import type {
  ActivationMode,
  AppScopeKey,
  BackendHealthStatus,
  RescoreRequest,
  RescoreResponse,
  VoidInputSettings,
} from './types';

export type RuntimeMessage =
  | { type: 'RESCORE_CLAUSE'; payload: RescoreRequest }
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
  | { type: 'SETTINGS_UPDATED'; payload: VoidInputSettings };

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

export type RuntimeResponseMap = {
  RESCORE_CLAUSE: RescoreResponse;
  GET_BACKEND_STATUS: BackendHealthStatus;
  GET_TAB_IME_STATE: TabImeStateSnapshot;
  TOGGLE_TAB_IME_STATE: TabImeStateSnapshot;
  SETTINGS_UPDATED: { ok: boolean };
};
