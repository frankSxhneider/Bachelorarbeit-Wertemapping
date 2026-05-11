import { createSlice, createAsyncThunk } from "@reduxjs/toolkit";
import { mtMatchingApi } from "../../apis/mtMatching.api";

// ── Types ────────────────────────────────────────────────────────────

export interface AiStatus {
  embedding_ok: boolean;
  chat_ok: boolean;
  fabric_ok: boolean;
  embedding_model: string;
  chat_model: string;
  endpoint: string;
  embedding_error?: string;
  chat_error?: string;
  fabric_error?: string;
  mt_model_ready?: boolean;
  mapping_model_ready?: boolean;
}

export interface ScopeRecommendationFeatures {
  dimension_match: number;
  scope_dim_exact: number;
  system_match: number;
  col_name_sim: number;
  token_jaccard_col: number;
  value_overlap: number;
  embedding_sim: number;
}

export interface ScopeRecommendation {
  mapping_table: string;
  dimension: string;
  score: number;
  rank: number;
  features: ScopeRecommendationFeatures;
  explanation?: string;
}

// ── Dual-Level Types ─────────────────────────────────────────────────

export interface ColumnFeatures {
  semantic_col_dim_sim: number;
  name_pattern_sim: number;
  scope_col_dim_match: number;
  value_overlap_signal: number;
  value_semantic_sim: number;
}

export interface DerivationSuggestion {
  dimension: string;
  transactional_data_table_name: string;
  derivation_logic?: string;
  derivation_logic_code?: string;
  mapping_input_parameter?: string;
  score: number;
  match_type: string;
}

export interface DefinedValueSuggestion {
  dimension: string;
  transactional_data_table_name: string;
  defined_values?: string;
  score: number;
  match_type: string;
}

export interface TypeRecommendation {
  mapping_type: string;
  type_score: number;
  type_rank: number;
  derivation_suggestions?: DerivationSuggestion[];
  defined_value_suggestions?: DefinedValueSuggestion[];
}

export interface ColumnRecommendation {
  column_name: string;
  column_score: number;
  column_rank: number;
  column_features: ColumnFeatures;
  mapping_tables: ScopeRecommendation[];
  is_exact_match?: boolean;
}

export interface MappingRecommendationResponse {
  column_recommendations: ColumnRecommendation[];
  type_recommendations: TypeRecommendation[];
  explanation?: string;
  primary_type?: string;
  model_version: string;
  scoring_mode: string;
  dimension_is_new: boolean;
}

export interface MtValuesResult {
  mt_name: string;
  columns: string[];
  rows: Record<string, unknown>[];
  total_rows: number;
  distinct_comparison_values: string[];
}

interface MTMatchingState {
  availableTables: string[];
  availableDimensions: string[];
  tableColumns: string[];
  recommendations: ScopeRecommendation[];
  scoringMode: string;
  modelVersion: string;
  selectedTable: string;
  selectedColumn: string;
  selectedDimension: string;
  loading: boolean;
  columnsLoading: boolean;
  error: string | null;
  aiStatus: AiStatus | null;
  aiStatusLoading: boolean;
  aiStatusError: string | null;
  // Dual-level
  columnRecommendations: ColumnRecommendation[];
  typeRecommendations: TypeRecommendation[];
  mappingExplanation: string;
  primaryType: string;
  dimensionIsNew: boolean;
  mappingLoading: boolean;
  mappingError: string | null;
  // MT table values cache: mt_name → result or null (not-found / error)
  mtValuesCache: Record<string, MtValuesResult | null>;
  mtValuesLoading: Record<string, boolean>;
  // Column distinct values cache: "tableName::columnName" → string[]
  columnValuesCache: Record<string, string[]>;
  columnValuesLoading: Record<string, boolean>;
  // Feedback: key = "column_name::mt_name", value = action taken
  mtFeedbackProcessed: Record<string, string>;
}

const initialState: MTMatchingState = {
  availableTables: [],
  availableDimensions: [],
  tableColumns: [],
  recommendations: [],
  scoringMode: "",
  modelVersion: "",
  selectedTable: "",
  selectedColumn: "",
  selectedDimension: "",
  loading: false,
  columnsLoading: false,
  error: null,
  aiStatus: null,
  aiStatusLoading: false,
  aiStatusError: null,
  // Dual-level
  columnRecommendations: [],
  typeRecommendations: [],
  mappingExplanation: "",
  primaryType: "",
  dimensionIsNew: false,
  mappingLoading: false,
  mappingError: null,
  mtValuesCache: {},
  mtValuesLoading: {},
  columnValuesCache: {},
  columnValuesLoading: {},
  mtFeedbackProcessed: {},
};

// ── Async thunks ─────────────────────────────────────────────────────

export const fetchAvailableTables = createAsyncThunk(
  "mtMatching/fetchAvailableTables",
  async (_, { rejectWithValue }) => {
    try {
      const res = await mtMatchingApi.getAvailableTables();
      return res.data.tables as string[];
    } catch (e: any) {
      return rejectWithValue(e?.response?.data?.detail ?? "Fehler beim Laden der Tabellen.");
    }
  }
);

export const fetchAvailableDimensions = createAsyncThunk(
  "mtMatching/fetchAvailableDimensions",
  async (_, { rejectWithValue }) => {
    try {
      const res = await mtMatchingApi.getAvailableDimensions();
      return res.data.dimensions as string[];
    } catch (e: any) {
      return rejectWithValue(e?.response?.data?.detail ?? "Fehler beim Laden der Dimensionen.");
    }
  }
);

export const fetchTableColumnsForMT = createAsyncThunk(
  "mtMatching/fetchTableColumnsForMT",
  async (tableName: string, { rejectWithValue }) => {
    try {
      const res = await mtMatchingApi.getTableColumnsForMT(tableName);
      return res.data.columns as string[];
    } catch (e: any) {
      return rejectWithValue(e?.response?.data?.detail ?? "Fehler beim Laden der Spalten.");
    }
  }
);

export const fetchRecommendations = createAsyncThunk(
  "mtMatching/fetchRecommendations",
  async (
    payload: {
      transactional_table: string;
      column_name: string;
      dimension: string;
    },
    { rejectWithValue }
  ) => {
    const wait = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));
    const retryableStatuses = new Set([502, 503, 504]);

    for (let attempt = 0; attempt < 3; attempt += 1) {
      try {
        const res = await mtMatchingApi.recommendScope(payload);
        return res.data as {
          recommendations: ScopeRecommendation[];
          model_version: string;
          scoring_mode: string;
        };
      } catch (e: any) {
        const status = e?.response?.status;
        const isNetworkError = !e?.response;
        const shouldRetry = attempt < 2 && (isNetworkError || retryableStatuses.has(status));

        if (!shouldRetry) {
          return rejectWithValue(e?.response?.data?.detail ?? "Fehler beim Generieren der Empfehlungen.");
        }

        await wait(1000 * (attempt + 1));
      }
    }

    return rejectWithValue("Fehler beim Generieren der Empfehlungen.");
  }
);

export const fetchAiStatus = createAsyncThunk(
  "mtMatching/fetchAiStatus",
  async (_, { rejectWithValue }) => {
    const wait = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));
    const retryableStatuses = new Set([502, 503, 504]);

    for (let attempt = 0; attempt < 3; attempt += 1) {
      try {
        const res = await mtMatchingApi.getAiStatus();
        return res.data as AiStatus;
      } catch (e: any) {
        const status = e?.response?.status;
        const isNetworkError = !e?.response;
        const shouldRetry = attempt < 2 && (isNetworkError || retryableStatuses.has(status));

        if (!shouldRetry) {
          return rejectWithValue(e?.response?.data?.detail ?? "AI-Status konnte nicht geladen werden.");
        }

        await wait(1000 * (attempt + 1));
      }
    }

    try {
      const res = await mtMatchingApi.getAiStatus();
      return res.data as AiStatus;
    } catch (e: any) {
      return rejectWithValue(e?.response?.data?.detail ?? "AI-Status konnte nicht geladen werden.");
    }
  }
);

export const fetchMappingRecommendation = createAsyncThunk(
  "mtMatching/fetchMappingRecommendation",
  async (
    payload: {
      transactional_table: string;
      dimension: string;
      column_name?: string;
      language?: string;
    },
    { rejectWithValue }
  ) => {
    try {
      const res = await mtMatchingApi.recommendMapping(payload);
      return res.data as MappingRecommendationResponse;
    } catch (e: any) {
      return rejectWithValue(e?.response?.data?.detail ?? "Fehler beim Generieren der Empfehlungen.");
    }
  }
);

export const fetchMtValues = createAsyncThunk(
  "mtMatching/fetchMtValues",
  async (mt_name: string, { rejectWithValue }) => {
    try {
      const res = await mtMatchingApi.getMtValues(mt_name);
      return res.data as MtValuesResult;
    } catch (e: any) {
      return rejectWithValue({ mt_name, error: e?.response?.data?.detail ?? "Fehler beim Laden." });
    }
  }
);

export const sendMTFeedback = createAsyncThunk(
  "mtMatching/sendMTFeedback",
  async (
    payload: {
      transactional_table: string;
      dimension: string;
      column_name?: string;
      recommended_mapping_table: string;
      recommended_type: string;
      action: "accept" | "reject" | "correct";
      corrected_mapping_table?: string;
      user_id: string;
      note?: string;
    },
    { rejectWithValue }
  ) => {
    try {
      await mtMatchingApi.sendMtFeedback(payload);
      const key = `${payload.column_name ?? ""}::${payload.recommended_mapping_table}`;
      return { key, action: payload.action };
    } catch (e: any) {
      return rejectWithValue(e?.response?.data?.detail ?? "Feedback konnte nicht gespeichert werden.");
    }
  }
);

export const sendMTTypeFeedback = createAsyncThunk(
  "mtMatching/sendMTTypeFeedback",
  async (
    payload: {
      transactional_table: string;
      dimension: string;
      column_name?: string;
      recommended_type: string;
      correct_type: string;
      user_id: string;
    },
    { rejectWithValue }
  ) => {
    try {
      await mtMatchingApi.sendMtTypeFeedback(payload);
      const key = `type::${payload.transactional_table}::${payload.dimension}`;
      return { key, action: "type_corrected" };
    } catch (e: any) {
      return rejectWithValue(e?.response?.data?.detail ?? "Typ-Feedback konnte nicht gespeichert werden.");
    }
  }
);

export const sendMTColumnFeedback = createAsyncThunk(
  "mtMatching/sendMTColumnFeedback",
  async (
    payload: {
      transactional_table: string;
      dimension: string;
      column_name: string;
      was_correct: boolean;
      user_id: string;
    },
    { rejectWithValue }
  ) => {
    try {
      await mtMatchingApi.sendMtColumnFeedback(payload);
      const key = `column::${payload.column_name}::${payload.dimension}`;
      return { key, action: payload.was_correct ? "column_confirmed" : "column_rejected" };
    } catch (e: any) {
      return rejectWithValue(e?.response?.data?.detail ?? "Spalten-Feedback konnte nicht gespeichert werden.");
    }
  }
);

export const fetchColumnValues = createAsyncThunk(
  "mtMatching/fetchColumnValues",
  async (
    payload: { tableName: string; columnName: string },
    { rejectWithValue }
  ) => {
    try {
      const res = await mtMatchingApi.getColumnSample(payload.tableName, payload.columnName);
      return {
        key: `${payload.tableName}::${payload.columnName}`,
        values: res.data.sample_values as string[],
      };
    } catch (e: any) {
      return rejectWithValue({
        key: `${payload.tableName}::${payload.columnName}`,
        error: e?.response?.data?.detail ?? "Werte konnten nicht geladen werden.",
      });
    }
  }
);

// ── Slice ─────────────────────────────────────────────────────────────

const mtMatchingSlice = createSlice({
  name: "mtMatching",
  initialState,
  reducers: {
    setSelectedTable(state, action) {
      state.selectedTable = action.payload;
      state.selectedColumn = "";
      state.tableColumns = [];
      state.recommendations = [];
      state.columnRecommendations = [];
      state.typeRecommendations = [];
      state.mappingExplanation = "";
      state.error = null;
      state.mappingError = null;
      state.mtFeedbackProcessed = {};
    },
    setSelectedColumn(state, action) {
      state.selectedColumn = action.payload;
      state.recommendations = [];
      state.columnRecommendations = [];
      state.typeRecommendations = [];
      state.error = null;
      state.mappingError = null;
    },
    setSelectedDimension(state, action) {
      state.selectedDimension = action.payload;
      state.recommendations = [];
      state.columnRecommendations = [];
      state.typeRecommendations = [];
      state.error = null;
      state.mappingError = null;
    },
    clearRecommendations(state) {
      state.recommendations = [];
      state.columnRecommendations = [];
      state.typeRecommendations = [];
      state.mappingExplanation = "";
      state.error = null;
      state.mappingError = null;
      state.mtFeedbackProcessed = {};
    },
  },
  extraReducers: (builder) => {
    builder
      .addCase(fetchAvailableTables.fulfilled, (state, action) => {
        state.availableTables = action.payload;
      })
      .addCase(fetchAvailableDimensions.fulfilled, (state, action) => {
        state.availableDimensions = action.payload;
      })
      .addCase(fetchTableColumnsForMT.pending, (state) => {
        state.columnsLoading = true;
        state.tableColumns = [];
      })
      .addCase(fetchTableColumnsForMT.fulfilled, (state, action) => {
        state.columnsLoading = false;
        state.tableColumns = action.payload;
      })
      .addCase(fetchTableColumnsForMT.rejected, (state) => {
        state.columnsLoading = false;
      })
      .addCase(fetchRecommendations.pending, (state) => {
        state.loading = true;
        state.error = null;
        state.recommendations = [];
      })
      .addCase(fetchRecommendations.fulfilled, (state, action) => {
        state.loading = false;
        state.recommendations = action.payload.recommendations;
        state.modelVersion = action.payload.model_version;
        state.scoringMode = action.payload.scoring_mode;
      })
      .addCase(fetchRecommendations.rejected, (state, action) => {
        state.loading = false;
        state.error = action.payload as string;
      })
      // ── AI Status ──────────────────────────────────────────────────────────────
      .addCase(fetchAiStatus.pending, (state) => {
        state.aiStatusLoading = true;
        state.aiStatusError = null;
      })
      .addCase(fetchAiStatus.fulfilled, (state, action) => {
        state.aiStatusLoading = false;
        state.aiStatusError = null;
        state.aiStatus = action.payload;
      })
      .addCase(fetchAiStatus.rejected, (state, action) => {
        state.aiStatusLoading = false;
        state.aiStatusError = action.payload as string;
      })
      // ── Dual-Level Mapping Recommendation ───────────────────────────────────
      .addCase(fetchMappingRecommendation.pending, (state) => {
        state.mappingLoading = true;
        state.mappingError = null;
        state.columnRecommendations = [];
        state.typeRecommendations = [];
        state.mappingExplanation = "";
      })
      .addCase(fetchMappingRecommendation.fulfilled, (state, action) => {
        state.mappingLoading = false;
        state.columnRecommendations = action.payload.column_recommendations;
        state.typeRecommendations = action.payload.type_recommendations ?? [];
        state.mappingExplanation = action.payload.explanation ?? "";
        state.primaryType = action.payload.primary_type ?? "";
        state.dimensionIsNew = action.payload.dimension_is_new;
        state.modelVersion = action.payload.model_version;
        state.scoringMode = action.payload.scoring_mode;
        // Clear MT values cache and feedback on new recommendation
        state.mtValuesCache = {};
        state.mtValuesLoading = {};
        state.columnValuesCache = {};
        state.columnValuesLoading = {};
        state.mtFeedbackProcessed = {};
      })
      .addCase(fetchMappingRecommendation.rejected, (state, action) => {
        state.mappingLoading = false;
        state.mappingError = action.payload as string;
      })
      // ── MT Table Values ────────────────────────────────────────────────
      .addCase(fetchMtValues.pending, (state, action) => {
        state.mtValuesLoading[action.meta.arg] = true;
      })
      .addCase(fetchMtValues.fulfilled, (state, action) => {
        const { mt_name } = action.payload;
        state.mtValuesLoading[mt_name] = false;
        state.mtValuesCache[mt_name] = action.payload;
      })
      .addCase(fetchMtValues.rejected, (state, action) => {
        const payload = action.payload as { mt_name: string; error: string };
        if (payload?.mt_name) {
          state.mtValuesLoading[payload.mt_name] = false;
          state.mtValuesCache[payload.mt_name] = null;
        }
      })
      // ── MT Feedback ────────────────────────────────────────────────
      .addCase(sendMTFeedback.fulfilled, (state, action) => {
        state.mtFeedbackProcessed[action.payload.key] = action.payload.action;
      })
      .addCase(sendMTTypeFeedback.fulfilled, (state, action) => {
        state.mtFeedbackProcessed[action.payload.key] = action.payload.action;
      })
      .addCase(sendMTColumnFeedback.fulfilled, (state, action) => {
        state.mtFeedbackProcessed[action.payload.key] = action.payload.action;
      })
      // ── Column Values ────────────────────────────────────────────────────
      .addCase(fetchColumnValues.pending, (state, action) => {
        state.columnValuesLoading[`${action.meta.arg.tableName}::${action.meta.arg.columnName}`] = true;
      })
      .addCase(fetchColumnValues.fulfilled, (state, action) => {
        state.columnValuesLoading[action.payload.key] = false;
        state.columnValuesCache[action.payload.key] = action.payload.values;
      })
      .addCase(fetchColumnValues.rejected, (state, action) => {
        const p = action.payload as { key: string; error: string };
        if (p?.key) state.columnValuesLoading[p.key] = false;
      });
  },
});

export const {
  setSelectedTable,
  setSelectedColumn,
  setSelectedDimension,
  clearRecommendations,
} = mtMatchingSlice.actions;

export default mtMatchingSlice.reducer;
