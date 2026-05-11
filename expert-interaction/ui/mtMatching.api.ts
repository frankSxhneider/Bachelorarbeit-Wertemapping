import { server } from "../server/api";

const getAvailableTables = () => server.get("/available-tables");

const getAvailableDimensions = () => server.get("/available-dimensions");

const getTableColumnsForMT = (tableName: string) =>
  server.get(`/table-columns/${encodeURIComponent(tableName)}`);

const recommendScope = (body: {
  transactional_table: string;
  column_name: string;
  dimension: string;
  sample_values?: string[];
}) => server.post("/recommend-scope", body);

const recommendMapping = (body: {
  transactional_table: string;
  dimension: string;
  column_name?: string;
  sample_values?: string[];
  top_columns?: number;
  top_tables?: number;
  language?: string;
}) => server.post("/recommend-mapping", body);

const getAiStatus = () => server.get("/ai-status");

const getMtValues = (mt_name: string, limit = 50) =>
  server.get(`/mt-values?mt_name=${encodeURIComponent(mt_name)}&limit=${limit}`);

const sendMtFeedback = (payload: {
  transactional_table: string;
  dimension: string;
  column_name?: string;
  recommended_mapping_table: string;
  recommended_type: string;
  action: string;
  corrected_mapping_table?: string;
  user_id: string;
  note?: string;
}) => server.post("/mt-feedback", payload);

const getColumnSample = (tableName: string, columnName: string) =>
  server.get(
    `/table-sample?table=${encodeURIComponent(tableName)}&column=${encodeURIComponent(columnName)}&fast=true`
  );

const sendMtTypeFeedback = (payload: {
  transactional_table: string;
  dimension: string;
  column_name?: string;
  recommended_type: string;
  correct_type: string;
  user_id: string;
}) => server.post("/mt-feedback/type", payload);

const sendMtColumnFeedback = (payload: {
  transactional_table: string;
  dimension: string;
  column_name: string;
  was_correct: boolean;
  user_id: string;
}) => server.post("/mt-feedback/column", payload);

export const mtMatchingApi = {
  getAvailableTables,
  getAvailableDimensions,
  getTableColumnsForMT,
  recommendScope,
  recommendMapping,
  getAiStatus,
  getMtValues,
  getColumnSample,
  sendMtFeedback,
  sendMtTypeFeedback,
  sendMtColumnFeedback,
};
