import { server } from "../server/api";

const getAvailableTables = () => {
  return server.get("/available-tables");
};

const getAvailableDimensions = () => {
  return server.get("/available-dimensions");
};

const getTableColumnsForMapping = (tableName: string) => {
  return server.get(`/table-columns/${encodeURIComponent(tableName)}`);
};

const postSuggestions = (body: {
  source_values: string[];
  mapping_table_name?: string;
  dimension?: string;
  source_column_name?: string;
  target_column_name?: string;
  source_system_hint?: string;
  transactional_table_name?: string;
  language?: string;
}) => {
  return server.post("/suggestions", body);
};

const submitFeedback = (body: {
  source_value: string;
  suggested_target: string;
  action: "accept" | "reject" | "correct";
  corrected_value?: string;
  user_id: string;
  mapping_table?: string;
  dimension?: string;
  source_column?: string;
}) => {
  return server.post("/feedback", body);
};

const getFeedback = () => {
  return server.get("/feedback");
};

const getModelStatus = () => {
  return server.get("/model/status");
};

const getScopes = () => {
  return server.get("/scopes");
};

const getColumns = () => {
  return server.get("/columns");
};

const getTableColumns = () => {
  return server.get("/table-columns");
};

export const mappingApi = {
  getAvailableTables,
  getAvailableDimensions,
  getTableColumnsForMapping,
  postSuggestions,
  submitFeedback,
  getFeedback,
  getModelStatus,
  getScopes,
  getColumns,
  getTableColumns,
};
