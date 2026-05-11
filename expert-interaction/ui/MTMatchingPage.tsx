import React, { useEffect } from "react";
import {
  Alert,
  Autocomplete,
  Box,
  Button,
  Chip,
  CircularProgress,
  Divider,
  IconButton,
  Stack,
  TextField,
  Tooltip,
  Typography,
} from "@mui/material";
import { useTranslation } from "react-i18next";
import ExplanationBox from "../../ui/ExplanationBox";
import CheckCircleIcon from "@mui/icons-material/CheckCircle";
import ErrorIcon from "@mui/icons-material/Error";
import HelpOutlineIcon from "@mui/icons-material/HelpOutline";
import RefreshIcon from "@mui/icons-material/Refresh";
import TableViewIcon from "@mui/icons-material/BackupTable";
import { useAppDispatch, useAppSelector } from "../../store/store";
import {
  fetchAvailableTables,
  fetchAvailableDimensions,
  fetchTableColumnsForMT,
  fetchMappingRecommendation,
  fetchAiStatus,
  fetchColumnValues,
  setSelectedTable,
  setSelectedColumn,
  setSelectedDimension,
  fetchMtValues,
  sendMTFeedback,
  sendMTTypeFeedback,
  sendMTColumnFeedback,
} from "../../features/mtMatching/mtMatchingSlice";
import MappingResults from "./components/MappingResults";
import store from "../../store/store";

const MTMatchingPage: React.FC = () => {
  const { t, i18n } = useTranslation();
  const dispatch = useAppDispatch();
  const {
    availableTables,
    availableDimensions,
    tableColumns,
    selectedTable,
    selectedColumn,
    selectedDimension,
    columnsLoading,
    aiStatus,
    aiStatusLoading,
    aiStatusError,
    columnRecommendations,
    mappingExplanation,
    primaryType,
    mappingLoading,
    mappingError,
    typeRecommendations,
    mtValuesCache,
    mtValuesLoading,
    columnValuesCache,
    columnValuesLoading,
    mtFeedbackProcessed,
  } = useAppSelector((s) => s.mtMatching);
  const userId = useAppSelector((s) => s.user.id);

  useEffect(() => {
    dispatch(fetchAvailableTables());
    dispatch(fetchAvailableDimensions());
    dispatch(fetchAiStatus());
  }, [dispatch]);

  useEffect(() => {
    if (selectedTable) {
      dispatch(fetchTableColumnsForMT(selectedTable));
    }
  }, [dispatch, selectedTable]);

  const handleTableChange = (_: any, value: string | null) => {
    const tbl = value ?? "";
    dispatch(setSelectedTable(tbl));
  };

  const handleColumnOpen = () => {
    if (selectedTable) {
      dispatch(fetchTableColumnsForMT(selectedTable));
    }
  };

  const canSearch =
    selectedTable !== "" && selectedDimension !== "";

  const handleRecommend = () => {
    if (!canSearch) return;
    dispatch(
      fetchMappingRecommendation({
        transactional_table: selectedTable,
        dimension: selectedDimension,
        column_name: selectedColumn || undefined,
        language: i18n.language.startsWith("en") ? "en" : "de",
      })
    );
  };

  const loadMtValuesIfNeeded = (mtName: string) => {
    const { mtValuesCache: currentCache, mtValuesLoading: currentLoading } = store.getState().mtMatching;
    if (currentCache[mtName] !== undefined || currentLoading[mtName]) {
      return null;
    }
    return dispatch(fetchMtValues(mtName));
  };

  const loadColumnValuesIfNeeded = (tableName: string, columnName: string) => {
    const key = `${tableName}::${columnName}`;
    const {
      columnValuesCache: currentCache,
      columnValuesLoading: currentLoading,
    } = store.getState().mtMatching;
    if (currentCache[key] !== undefined || currentLoading[key]) {
      return null;
    }
    return dispatch(fetchColumnValues({ tableName, columnName }));
  };

  useEffect(() => {
    const topColumn =
      columnRecommendations.find((columnRecommendation) => columnRecommendation.column_rank === 1) ??
      columnRecommendations[0];

    if (!selectedTable || !topColumn) {
      return;
    }

    const topTables = [...topColumn.mapping_tables]
      .sort((left, right) => left.rank - right.rank)
      .slice(0, 3);

    if (topTables.length === 0) {
      return;
    }

    let cancelled = false;
    const pendingRequests: Array<{ abort?: () => void }> = [];

    const runPrefetchQueue = async () => {
      const columnRequest = loadColumnValuesIfNeeded(selectedTable, topColumn.column_name);
      if (columnRequest) {
        pendingRequests.push(columnRequest);
        try {
          await columnRequest.unwrap();
        } catch {
          if (cancelled) {
            return;
          }
        }
      }

      for (const tableRecommendation of topTables) {
        if (cancelled) {
          return;
        }

        const mtRequest = loadMtValuesIfNeeded(tableRecommendation.mapping_table);
        if (!mtRequest) {
          continue;
        }

        pendingRequests.push(mtRequest);
        try {
          await mtRequest.unwrap();
        } catch {
          if (cancelled) {
            return;
          }
        }
      }
    };

    void runPrefetchQueue();

    return () => {
      cancelled = true;
      pendingRequests.forEach((request) => request.abort?.());
    };
  }, [columnRecommendations, dispatch, selectedTable]);

  return (
    <Box sx={{ p: 3, maxWidth: 900 }}>
      {/* Header */}
      <Stack direction="row" spacing={1} alignItems="center" mb={2}>
        <TableViewIcon color="primary" />
        <Typography variant="h5" fontWeight={600}>
          {t('mt_matching.title')}
        </Typography>
        <Tooltip title={t('mt_matching.tooltip')}>
          <IconButton size="small" sx={{ color: "text.secondary" }}>
            <HelpOutlineIcon fontSize="small" />
          </IconButton>
        </Tooltip>
      </Stack>

      {/* AI Status Badge */}
      <Stack direction="row" spacing={1} alignItems="center" mb={3} flexWrap="wrap">
        <Typography variant="body2" color="text.secondary" sx={{ mr: 0.5 }}>
          {t('common.systemStatus')}
        </Typography>
        {aiStatusLoading ? (
          <Chip
            icon={<CircularProgress size={12} />}
            label={t('common.checkingConnection')}
            size="small"
            variant="outlined"
          />
        ) : aiStatusError ? (
          <Chip
            icon={<ErrorIcon />}
            label={t('common.notReachable')}
            size="small"
            color="error"
            variant="outlined"
          />
        ) : aiStatus ? (
          <>
            <Tooltip
              title={
                aiStatus.embedding_ok
                  ? t('mt_matching.embeddingOk', { model: aiStatus.embedding_model })
                  : t('mt_matching.embeddingError', { error: aiStatus.embedding_error })
              }
            >
              <Chip
                icon={
                  aiStatus.embedding_ok ? (
                    <CheckCircleIcon fontSize="small" />
                  ) : (
                    <ErrorIcon fontSize="small" />
                  )
                }
                label={t('common.embedding')}
                size="small"
                color={aiStatus.embedding_ok ? "success" : "error"}
                variant="outlined"
              />
            </Tooltip>
            <Tooltip
              title={
                aiStatus.chat_ok
                  ? t('mt_matching.chatOk', { model: aiStatus.chat_model })
                  : t('mt_matching.chatError', { error: aiStatus.chat_error })
              }
            >
              <Chip
                icon={
                  aiStatus.chat_ok ? (
                    <CheckCircleIcon fontSize="small" />
                  ) : (
                    <ErrorIcon fontSize="small" />
                  )
                }
                label={t('common.chat')}
                size="small"
                color={aiStatus.chat_ok ? "success" : "error"}
                variant="outlined"
              />
            </Tooltip>
            <Tooltip
              title={
                aiStatus.fabric_ok
                  ? t('mt_matching.fabricOk')
                  : t('mt_matching.fabricError', { error: aiStatus.fabric_error })
              }
            >
              <Chip
                icon={
                  aiStatus.fabric_ok ? (
                    <CheckCircleIcon fontSize="small" />
                  ) : (
                    <ErrorIcon fontSize="small" />
                  )
                }
                label={t('common.fabric')}
                size="small"
                color={aiStatus.fabric_ok ? "success" : "error"}
                variant="outlined"
              />
            </Tooltip>
            <Tooltip title={aiStatus.mt_model_ready ? t('mt_matching.mtModelLoaded') : t('mt_matching.mtModelNotLoaded')}>
              <Chip
                icon={aiStatus.mt_model_ready ? <CheckCircleIcon fontSize="small" /> : <HelpOutlineIcon fontSize="small" />}
                label={t('mt_matching.mtModel')}
                size="small"
                color={aiStatus.mt_model_ready ? "success" : "default"}
                variant="outlined"
              />
            </Tooltip>
          </>
        ) : (
          <Chip
            icon={<HelpOutlineIcon />}
            label={t('common.unknown')}
            size="small"
            variant="outlined"
          />
        )}
        <Tooltip title={t('common.reloadStatus')}>
          <IconButton
            size="small"
            onClick={() => dispatch(fetchAiStatus())}
            disabled={aiStatusLoading}
          >
            <RefreshIcon fontSize="small" />
          </IconButton>
        </Tooltip>
      </Stack>

      <Divider sx={{ mb: 3 }} />

      {/* Input section */}
      <Stack spacing={2} mb={3}>
        {/* Table selector */}
        <Autocomplete
          options={availableTables}
          value={selectedTable || null}
          onChange={handleTableChange}
          renderInput={(params) => (
            <TextField
              {...params}
              label={t('mt_matching.tableLabel')}
              size="small"
            />
          )}
        />

        {/* Dimension selector (freeSolo for new dimensions) */}
        <Autocomplete
          freeSolo
          options={availableDimensions}
          value={selectedDimension || null}
          onChange={(_: any, v: string | null) => dispatch(setSelectedDimension(v ?? ""))}
          onInputChange={(_: any, v: string, reason: string) => {
            if (reason === "input") dispatch(setSelectedDimension(v));
          }}
          renderInput={(params) => (
            <TextField
              {...params}
              label={t('mt_matching.dimensionLabel')}
              placeholder={t('mt_matching.dimensionPlaceholder')}
              size="small"
            />
          )}
        />

        {/* Column selector (optional) */}
        <Autocomplete
          key={selectedTable || "no-table"}
          options={selectedTable ? tableColumns : []}
          value={selectedColumn || null}
          disabled={!selectedTable}
          loading={columnsLoading}
          openOnFocus
          onOpen={handleColumnOpen}
          noOptionsText={
            !selectedTable
              ? t('mt_matching.columnPlaceholderNoTable')
              : columnsLoading
              ? t('common.loading')
              : t('common.noData')
          }
          onChange={(_: any, v: string | null) => dispatch(setSelectedColumn(v ?? ""))}
          renderInput={(params) => (
            <TextField
              {...params}
              label={t('mt_matching.columnLabel')}
              placeholder={selectedTable ? t('mt_matching.columnPlaceholder') : t('mt_matching.columnPlaceholderNoTable')}
              size="small"
              autoComplete="off"
              helperText={selectedTable && !selectedColumn ? t('mt_matching.columnHelper') : undefined}
              InputProps={{
                ...params.InputProps,
                endAdornment: (
                  <>
                    {columnsLoading ? <CircularProgress size={16} /> : null}
                    {params.InputProps.endAdornment}
                  </>
                ),
              }}
              inputProps={{
                ...params.inputProps,
                autoComplete: "new-password",
                spellCheck: "false",
              }}
            />
          )}
        />

        <Button
          variant="contained"
          onClick={handleRecommend}
          disabled={!canSearch || mappingLoading}
          startIcon={mappingLoading ? <CircularProgress size={16} color="inherit" /> : <TableViewIcon />}
          sx={{ alignSelf: "flex-start" }}
        >
          {t('mt_matching.generateBtn')}
        </Button>
      </Stack>

      {/* LLM Explanation -- direkt unter dem Button */}
      {mappingLoading && (
        <Alert severity="info" sx={{ mb: 2 }} icon={<CircularProgress size={16} />}>
          <Typography variant="body2" color="text.secondary">
            {t('mt_matching.loadingExplanation')}
          </Typography>
        </Alert>
      )}
      {!mappingLoading && (mappingExplanation || columnRecommendations.length > 0) && (
        <Alert severity="info" sx={{ mb: 2 }} icon={false}>
          {mappingExplanation ? (
            <ExplanationBox text={mappingExplanation} />
          ) : (
            <Typography variant="body2" color="text.secondary">
              {selectedTable && selectedDimension
                ? t('mt_matching.recommendationsGeneratedFull', { table: selectedTable, dimension: selectedDimension })
                : t('mt_matching.recommendationsGenerated')}
            </Typography>
          )}
        </Alert>
      )}

      {/* Error */}
      {mappingError && (
        <Alert severity="error" sx={{ mb: 2 }}>
          {mappingError}
        </Alert>
      )}

      {/* Dual-Level Results */}
      {(columnRecommendations.length > 0 || typeRecommendations.length > 0) && (
        <MappingResults
          columnRecommendations={columnRecommendations}
          typeRecommendations={typeRecommendations}
          primaryType={primaryType}
          transactionalTable={selectedTable}
          dimension={selectedDimension}
          mtValuesCache={mtValuesCache}
          mtValuesLoading={mtValuesLoading}
          columnValuesCache={columnValuesCache}
          columnValuesLoading={columnValuesLoading}
          onLoadMtValues={loadMtValuesIfNeeded}
          onLoadColumnValues={loadColumnValuesIfNeeded}
          feedbackProcessed={mtFeedbackProcessed}
          onFeedback={(column_name: string, mt: string, action: "accept" | "reject" | "correct", corrected?: string, note?: string) =>
            dispatch(
              sendMTFeedback({
                transactional_table: selectedTable,
                dimension: selectedDimension,
                column_name,
                recommended_mapping_table: mt,
                recommended_type: primaryType || "mapping_table",
                action,
                corrected_mapping_table: corrected,
                user_id: userId || "anonymous",
                note,
              })
            )
          }
          onTypeFeedback={(recommended_type, correct_type) =>
            dispatch(
              sendMTTypeFeedback({
                transactional_table: selectedTable,
                dimension: selectedDimension,
                recommended_type,
                correct_type,
                user_id: userId || "anonymous",
              })
            )
          }
          onColumnFeedback={(column_name, was_correct) =>
            dispatch(
              sendMTColumnFeedback({
                transactional_table: selectedTable,
                dimension: selectedDimension,
                column_name,
                was_correct,
                user_id: userId || "anonymous",
              })
            )
          }
        />
      )}
    </Box>
  );
};

export default MTMatchingPage;
