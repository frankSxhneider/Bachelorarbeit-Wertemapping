import { createAsyncThunk, createSlice } from "@reduxjs/toolkit";

import { mappingApi } from "../../apis/mapping.api";

interface Candidate {
  target_value: string;
  score: number;
  rank: number;
}

interface SourceSuggestion {
  source_value: string;
  candidates: Candidate[];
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

interface FeedbackEntry {
  id: string;
  source_value: string;
  suggested_target: string;
  action: string;
  corrected_value?: string;
  user_id: string;
  timestamp: string;
}

interface ModelStatus {
  model_name: string;
  model_uuid: string;
  loaded_at: string;
  num_targets: number;
  num_scopes: number;
  model_feature_count: number;
  model_feature_compatible: boolean;
  overview_loaded: boolean;
  table_columns_loaded: number;
  mt_model_loaded: boolean;
  mt_model_name: string;
  mt_model_uuid: string;
  mt_model_feature_count: number;
}

export interface ScopeInfo {
  mapping_table_name: string;
  dimension: string;
  source_system_hint?: string;
  source_column_name?: string;
  target_column_name?: string;
  transactional_table_name?: string;
  observation_count?: number;
  request_count?: number;
  target_count?: number;
}

export interface ColumnInfo {
  transactional_data_table_name: string;
  dimension: string;
  mapping_input_parameter: string;
  fabric_table_name_map?: string;
}

export type TableColumnsMap = Record<string, string[]>;

interface LastRequestContext {
  mapping_table?: string;
  dimension?: string;
  source_column?: string;
  transactional_table?: string;
}

interface MappingState {
  suggestions: SourceSuggestion[];
  typeRecommendations: TypeRecommendation[];
  primaryType: string;
  modelVersion: string;
  scoringMode: string;
  dimensionIsNew: boolean;
  explanation: string;
  feedback: FeedbackEntry[];
  modelStatus: ModelStatus | null;
  scopes: ScopeInfo[];
  overviewColumns: ColumnInfo[];
  availableTables: string[];
  availableDimensions: string[];
  tableColumns: TableColumnsMap;
  loading: boolean;
  feedbackLoading: boolean;
  error: string | null;
  lastRequestContext: LastRequestContext | null;
}

export const fetchAvailableTables = createAsyncThunk(
  "mapping/fetchAvailableTables",
  async (_, { rejectWithValue }) => {
    try {
      const response = await mappingApi.getAvailableTables();
      return response.data.tables as string[];
    } catch (error: any) {
      return rejectWithValue(error?.response?.data?.detail ?? "Fehler beim Laden der Tabellen.");
    }
  }
);

export const fetchAvailableDimensions = createAsyncThunk(
  "mapping/fetchAvailableDimensions",
  async (_, { rejectWithValue }) => {
    try {
      const response = await mappingApi.getAvailableDimensions();
      return response.data.dimensions as string[];
    } catch (error: any) {
      return rejectWithValue(error?.response?.data?.detail ?? "Fehler beim Laden der Dimensionen.");
    }
  }
);

export const fetchTableColumnsForMapping = createAsyncThunk(
  "mapping/fetchTableColumnsForMapping",
  async (tableName: string, { rejectWithValue }) => {
    try {
      const response = await mappingApi.getTableColumnsForMapping(tableName);
      return {
        tableName,
        columns: response.data.columns as string[],
      };
    } catch (error: any) {
      return rejectWithValue(error?.response?.data?.detail ?? "Fehler beim Laden der Spalten.");
    }
  }
);

export const fetchSuggestions = createAsyncThunk(
  "mapping/fetchSuggestions",
  async (
    request: {
      source_values: string[];
      mapping_table_name?: string;
      dimension?: string;
      source_column_name?: string;
      target_column_name?: string;
      source_system_hint?: string;
      transactional_table_name?: string;
      language?: string;
    },
    { rejectWithValue }
  ) => {
    try {
      const response = await mappingApi.postSuggestions(request);
      return response.data;
    } catch (error: any) {
      return rejectWithValue(error?.response?.data?.detail ?? "Fehler beim Laden der Vorschläge.");
    }
  }
);

export const sendFeedback = createAsyncThunk(
  "mapping/sendFeedback",
  async (body: {
    source_value: string;
    suggested_target: string;
    action: "accept" | "reject" | "correct";
    corrected_value?: string;
    user_id: string;
    mapping_table?: string;
    dimension?: string;
    source_column?: string;
  }) => {
    const response = await mappingApi.submitFeedback(body);
    return response.data;
  }
);

export const fetchFeedback = createAsyncThunk("mapping/fetchFeedback", async () => {
  const response = await mappingApi.getFeedback();
  return response.data;
});

export const fetchModelStatus = createAsyncThunk("mapping/fetchModelStatus", async () => {
  const response = await mappingApi.getModelStatus();
  return response.data;
});

export const fetchScopes = createAsyncThunk("mapping/fetchScopes", async () => {
  const response = await mappingApi.getScopes();
  return response.data;
});

export const fetchColumns = createAsyncThunk("mapping/fetchColumns", async () => {
  const response = await mappingApi.getColumns();
  return response.data;
});

export const fetchTableColumns = createAsyncThunk("mapping/fetchTableColumns", async () => {
  const response = await mappingApi.getTableColumns();
  return response.data;
});

const initialState: MappingState = {
  suggestions: [],
  typeRecommendations: [],
  primaryType: "",
  modelVersion: "",
  scoringMode: "",
  dimensionIsNew: false,
  explanation: "",
  feedback: [],
  modelStatus: null,
  scopes: [],
  overviewColumns: [],
  availableTables: [],
  availableDimensions: [],
  tableColumns: {},
  loading: false,
  feedbackLoading: false,
  error: null,
  lastRequestContext: null,
};

const mappingSlice = createSlice({
  name: "mapping",
  initialState,
  reducers: {
    clearSuggestions: (state) => {
      state.suggestions = [];
      state.typeRecommendations = [];
      state.primaryType = "";
      state.modelVersion = "";
      state.scoringMode = "";
      state.dimensionIsNew = false;
      state.explanation = "";
    },
    clearError: (state) => {
      state.error = null;
    },
  },
  extraReducers: (builder) => {
    builder
      .addCase(fetchSuggestions.pending, (state) => {
        state.loading = true;
        state.error = null;
      })
      .addCase(fetchSuggestions.fulfilled, (state, action) => {
        state.loading = false;
        state.suggestions = action.payload.suggestions ?? [];
        state.typeRecommendations = action.payload.type_recommendations ?? [];
        state.primaryType = action.payload.primary_type ?? "";
        state.modelVersion = action.payload.model_version ?? "";
        state.scoringMode = action.payload.scoring_mode ?? "";
        state.dimensionIsNew = action.payload.dimension_is_new ?? false;
        state.explanation = action.payload.explanation ?? "";
        state.lastRequestContext = {
          mapping_table: action.payload.resolved_mapping_table_name ?? action.meta.arg.mapping_table_name,
          dimension: action.payload.resolved_dimension ?? action.meta.arg.dimension,
          source_column: action.payload.resolved_source_column_name ?? action.meta.arg.source_column_name,
          transactional_table:
            action.payload.resolved_transactional_table_name ?? action.meta.arg.transactional_table_name,
        };
      })
      .addCase(fetchSuggestions.rejected, (state, action) => {
        state.loading = false;
        state.error = (action.payload as string) || action.error.message || "Fehler beim Laden der Vorschläge";
      })
      .addCase(sendFeedback.pending, (state) => {
        state.feedbackLoading = true;
      })
      .addCase(sendFeedback.fulfilled, (state) => {
        state.feedbackLoading = false;
      })
      .addCase(sendFeedback.rejected, (state, action) => {
        state.feedbackLoading = false;
        state.error = action.error.message || "Fehler beim Senden des Feedbacks";
      })
      .addCase(fetchFeedback.fulfilled, (state, action) => {
        state.feedback = action.payload.feedback;
      })
      .addCase(fetchModelStatus.fulfilled, (state, action) => {
        state.modelStatus = action.payload;
      })
      .addCase(fetchScopes.pending, (state) => {
        state.loading = true;
      })
      .addCase(fetchScopes.fulfilled, (state, action) => {
        state.loading = false;
        state.scopes = action.payload.scopes;
      })
      .addCase(fetchScopes.rejected, (state, action) => {
        state.loading = false;
        state.error = "Backend nicht erreichbar: " + (action.error.message || "Verbindungsfehler");
      })
      .addCase(fetchAvailableTables.fulfilled, (state, action) => {
        state.availableTables = action.payload;
      })
      .addCase(fetchAvailableDimensions.fulfilled, (state, action) => {
        state.availableDimensions = action.payload;
      })
      .addCase(fetchTableColumnsForMapping.fulfilled, (state, action) => {
        state.tableColumns[action.payload.tableName] = action.payload.columns;
      })
      .addCase(fetchColumns.fulfilled, (state, action) => {
        state.overviewColumns = action.payload.columns;
      })
      .addCase(fetchTableColumns.fulfilled, (state, action) => {
        state.tableColumns = action.payload.table_columns;
      });
  },
});

export const { clearSuggestions, clearError } = mappingSlice.actions;
export default mappingSlice.reducer;
