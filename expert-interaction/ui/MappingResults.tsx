import React, { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import {
  Accordion,
  AccordionDetails,
  AccordionSummary,
  Alert,
  Box,
  Button,
  Card,
  CardContent,
  Chip,
  CircularProgress,
  Divider,
  IconButton,
  Stack,
  Table,
  TableBody,
  TableCell,
  TableContainer,
  TableHead,
  TableRow,
  TextField,
  Tooltip,
  Typography,
} from "@mui/material";
import CancelIcon from "@mui/icons-material/Cancel";
import CheckCircleOutlineIcon from "@mui/icons-material/CheckCircleOutline";
import DownloadIcon from "@mui/icons-material/Download";
import EditIcon from "@mui/icons-material/Edit";
import EmojiEventsIcon from "@mui/icons-material/EmojiEvents";
import ExpandMoreIcon from "@mui/icons-material/ExpandMore";
import ListAltIcon from "@mui/icons-material/ListAlt";
import GridOnIcon from "@mui/icons-material/GridOn";
import VerifiedIcon from "@mui/icons-material/Verified";
import * as XLSX from "xlsx";
import {
  ColumnRecommendation,
  ScopeRecommendation,
  TypeRecommendation,
  MtValuesResult,
} from "../../../features/mtMatching/mtMatchingSlice";

const normalizeValue = (value: unknown): string =>
  String(value ?? "").trim().toLowerCase();

const DISPLAY_VALUE_LIMIT = 25;

const clampScore = (value: number): number => Math.min(Math.max(value, 0), 1);

const formatPercent = (value: number, digits = 1): string =>
  `${(clampScore(value) * 100).toFixed(digits)}%`;

const formatScorePercent = (value: number): string =>
  clampScore(value) >= 0.9995 ? "100%" : formatPercent(value, 1);

const sanitizeFileSegment = (value: string): string =>
  String(value || "")
    .trim()
    .replace(/[\\/:*?"<>|]+/g, "_")
    .replace(/\s+/g, "_")
    .slice(0, 40) || "export";

const uniqueValues = (values: string[]): string[] => {
  const seen = new Set<string>();
  const result: string[] = [];

  for (const value of values) {
    const raw = String(value ?? "").trim();
    const normalized = normalizeValue(raw);
    if (!normalized || seen.has(normalized)) {
      continue;
    }
    seen.add(normalized);
    result.push(raw);
  }

  return result;
};

const feedbackInputSx = {
  width: 240,
  maxWidth: "100%",
  flex: "0 1 auto",
  "& .MuiOutlinedInput-root": {
    width: "100%",
    height: 32,
    borderRadius: 1.5,
    backgroundColor: "background.paper",
    transition: "border-color 0.2s ease, box-shadow 0.2s ease",
    alignItems: "center",
    "& fieldset": {
      borderColor: "rgba(15, 23, 42, 0.08)",
    },
    "&.Mui-focused": {
      boxShadow: "0 0 0 3px rgba(25, 118, 210, 0.12)",
      "& fieldset": {
        borderColor: "primary.main",
        borderWidth: 1,
      },
    },
  },
  "& .MuiOutlinedInput-input": {
    boxSizing: "border-box",
    height: 32,
    fontSize: 12,
    padding: "0 10px",
  },
};

interface Props {
  columnRecommendations: ColumnRecommendation[];
  typeRecommendations: TypeRecommendation[];
  primaryType?: string;
  mtValuesCache?: Record<string, MtValuesResult | null>;
  mtValuesLoading?: Record<string, boolean>;
  columnValuesCache?: Record<string, string[]>;
  columnValuesLoading?: Record<string, boolean>;
  onLoadMtValues?: (mt_name: string) => void;
  onLoadColumnValues?: (tableName: string, columnName: string) => void;
  onFeedback?: (column_name: string, mt: string, action: "accept" | "reject" | "correct", corrected?: string, note?: string) => void;
  feedbackProcessed?: Record<string, string>;
  // Type-level and column-level feedback
  onTypeFeedback?: (recommended_type: string, correct_type: string) => void;
  onColumnFeedback?: (column_name: string, was_correct: boolean) => void;
  dimension?: string;
  transactionalTable?: string;
}

const typeColors: Record<string, "primary"> = {
  mapping_table: "primary",
};

const CompactFeatureList: React.FC<{ features: Record<string, number> }> = ({ features }) => {
  const { t } = useTranslation();
  const top3 = Object.entries(features)
    .filter(([, v]) => v > 0)
    .sort(([, a], [, b]) => b - a)
    .slice(0, 3);
  if (top3.length === 0) return null;
  return (
    <Stack direction="row" spacing={0.5} flexWrap="wrap" sx={{ mt: 0.5, mb: 0.25 }}>
      {top3.map(([key, val]) => (
        <Chip
          key={key}
          size="small"
          label={`${t(`mapping_results.features.${key}`, { defaultValue: key })} ${formatPercent(val, 1)}`}
          variant="outlined"
          color={val >= 0.7 ? "success" : val >= 0.4 ? "warning" : "default"}
          sx={{ fontSize: 10, height: 20, "& .MuiChip-label": { px: 0.75 } }}
        />
      ))}
    </Stack>
  );
};

const MTCard: React.FC<{
  rec: ScopeRecommendation;
  transactionalTable?: string;
  values?: MtValuesResult | null;
  valuesLoading?: boolean;
  onLoadValues?: () => void;
  sourceColumnName: string;
  sourceColumnValues?: string[];
  sourceColumnValuesLoading?: boolean;
  onLoadSourceColumnValues?: () => void;
  onFeedback?: (action: "accept" | "reject" | "correct", corrected?: string, note?: string) => void;
  feedbackAction?: string;
}> = ({
  rec,
  transactionalTable,
  values,
  valuesLoading,
  onLoadValues,
  sourceColumnName,
  sourceColumnValues,
  sourceColumnValuesLoading,
  onLoadSourceColumnValues,
  onFeedback,
  feedbackAction,
}) => {
  const { t, i18n } = useTranslation();
  const [expanded, setExpanded] = useState(false);
  const [correcting, setCorrecting] = useState(false);
  const [correctedMt, setCorrectedMt] = useState("");
  const [noteOpen, setNoteOpen] = useState(false);
  const [noteDraft, setNoteDraft] = useState("");
  const [noteSent, setNoteSent] = useState(false);
  const [showMatchedValues, setShowMatchedValues] = useState(true);
  const [showUnmatchedValues, setShowUnmatchedValues] = useState(false);

  const handleExpand = () => {
    if (!expanded && values === undefined && !valuesLoading && onLoadValues) {
      onLoadValues();
    }
    if (!expanded && sourceColumnValues === undefined && !sourceColumnValuesLoading && onLoadSourceColumnValues) {
      onLoadSourceColumnValues();
    }
    setExpanded((p) => !p);
  };

  const normalizedSourceValues = new Set((sourceColumnValues ?? []).map(normalizeValue).filter(Boolean));
  const matchableColumns = values?.columns?.filter((col) => /source|from|input|wert|value|key/i.test(col)) ?? [];
  const comparisonColumns = matchableColumns.length > 0 ? matchableColumns : values?.columns ?? [];
  const previewMatchedSourceValues = new Set<string>();
  if (values?.rows) {
    for (const row of values.rows) {
      for (const col of comparisonColumns) {
        const normalized = normalizeValue(row[col]);
        if (normalized && normalizedSourceValues.has(normalized)) {
          previewMatchedSourceValues.add(normalized);
        }
      }
    }
  }
  const fullComparisonValues = new Set((values?.distinct_comparison_values ?? []).map(normalizeValue).filter(Boolean));
  const matchedSourceValues = fullComparisonValues.size > 0 ? fullComparisonValues : previewMatchedSourceValues;
  const matchedDisplayValues = (sourceColumnValues ?? []).filter((value, index, arr) => {
    const normalized = normalizeValue(value);
    return normalized && matchedSourceValues.has(normalized) && arr.findIndex((v) => normalizeValue(v) === normalized) === index;
  });
  const unmatchedDisplayValues = (sourceColumnValues ?? []).filter((value, index, arr) => {
    const normalized = normalizeValue(value);
    return normalized && !matchedSourceValues.has(normalized) && arr.findIndex((v) => normalizeValue(v) === normalized) === index;
  });
  const displayedMatchedValues = matchedDisplayValues.slice(0, DISPLAY_VALUE_LIMIT);
  const displayedUnmatchedValues = unmatchedDisplayValues.slice(0, DISPLAY_VALUE_LIMIT);
  const exportReady = !valuesLoading && !sourceColumnValuesLoading && values && sourceColumnValues !== undefined;

  const handleExport = () => {
    if (!values || sourceColumnValues === undefined) {
      return;
    }

    const isEnglish = i18n.language.startsWith("en");
    const sourceValuesFull = uniqueValues(sourceColumnValues ?? []);
    const matchedValuesFull = uniqueValues(matchedDisplayValues);
    const unmatchedValuesFull = uniqueValues(unmatchedDisplayValues);
    const maxCoverageLength = Math.max(matchedValuesFull.length, unmatchedValuesFull.length, 1);

    const summaryRows = [
      { field: isEnglish ? "Exported At" : "Exportiert am", value: new Date().toLocaleString(isEnglish ? "en-GB" : "de-DE") },
      { field: isEnglish ? "Mapping Table" : "Mapping-Tabelle", value: rec.mapping_table },
      { field: isEnglish ? "Source Column" : "Quellspalte", value: sourceColumnName },
      { field: isEnglish ? "Transactional Table" : "Fakt-Tabelle", value: transactionalTable || "" },
      { field: isEnglish ? "Dimension" : "Dimension", value: rec.dimension },
      { field: isEnglish ? "Recommendation Rank" : "Empfehlungsrang", value: rec.rank },
      { field: isEnglish ? "Recommendation Score" : "Empfehlungsscore", value: formatScorePercent(rec.score) },
      { field: isEnglish ? "Source Distinct Values" : "Distinct-Values Quellspalte", value: sourceValuesFull.length },
      { field: isEnglish ? "Contained Values" : "Enthaltene Werte", value: matchedValuesFull.length },
      { field: isEnglish ? "Missing Values" : "Nicht enthaltene Werte", value: unmatchedValuesFull.length },
      { field: isEnglish ? "MT Preview Rows Exported" : "Exportierte MT-Vorschauzeilen", value: values.rows.length },
      { field: isEnglish ? "MT Total Rows" : "MT-Gesamtzeilen", value: values.total_rows },
      {
        field: isEnglish ? "Preview Note" : "Hinweis Vorschau",
        value: isEnglish
          ? "The table sheet contains the currently loaded preview rows from the UI; contained and missing distinct values are exported in full."
          : "Das Tabellenblatt enthaelt die aktuell in der UI geladene Vorschau der MT-Zeilen; enthaltene und nicht enthaltene Distinct-Values werden vollstaendig exportiert.",
      },
    ];

    const coverageRows = Array.from({ length: maxCoverageLength }, (_, index) => ({
      [isEnglish ? "Contained Values" : "Enthaltene Werte"]: matchedValuesFull[index] ?? "",
      [isEnglish ? "Missing Values" : "Nicht enthaltene Werte"]: unmatchedValuesFull[index] ?? "",
    }));

    const statusRows = sourceValuesFull.map((value) => ({
      [isEnglish ? "Mapping Table" : "Mapping-Tabelle"]: rec.mapping_table,
      [isEnglish ? "Source Column" : "Quellspalte"]: sourceColumnName,
      [isEnglish ? "Dimension" : "Dimension"]: rec.dimension,
      [isEnglish ? "Source Value" : "Quellwert"]: value,
      [isEnglish ? "Present In Mapping Table" : "In Mapping-Tabelle vorhanden"]: matchedSourceValues.has(normalizeValue(value))
        ? (isEnglish ? "Yes" : "Ja")
        : (isEnglish ? "No" : "Nein"),
      [isEnglish ? "Status" : "Status"]: matchedSourceValues.has(normalizeValue(value))
        ? (isEnglish ? "Contained" : "Enthalten")
        : (isEnglish ? "Missing" : "Nicht enthalten"),
    }));

    const previewRows = values.rows.length > 0
      ? values.rows.map((row, index) => ({
          [isEnglish ? "Preview Row" : "Vorschauzeile"]: index + 1,
          ...row,
        }))
      : [{ [isEnglish ? "Note" : "Hinweis"]: isEnglish ? "No preview rows loaded." : "Keine Vorschauzeilen geladen." }];

    const workbook = XLSX.utils.book_new();
    XLSX.utils.book_append_sheet(workbook, XLSX.utils.json_to_sheet(summaryRows), isEnglish ? "Summary" : "Uebersicht");
    XLSX.utils.book_append_sheet(workbook, XLSX.utils.json_to_sheet(coverageRows), isEnglish ? "Coverage" : "Abgleich");
    XLSX.utils.book_append_sheet(workbook, XLSX.utils.json_to_sheet(statusRows), isEnglish ? "Source Values" : "Quellwerte");
    XLSX.utils.book_append_sheet(workbook, XLSX.utils.json_to_sheet(previewRows), isEnglish ? "MT Preview" : "MT Vorschau");

    const output = XLSX.write(workbook, { bookType: "xlsx", type: "array" });
    const blob = new Blob([output], {
      type: "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `${sanitizeFileSegment(rec.mapping_table)}_${sanitizeFileSegment(sourceColumnName)}_values_export.xlsx`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
  };

  const getCellMatchState = (columnName: string, value: unknown): "match" | "miss" | "neutral" => {
    const normalized = normalizeValue(value);
    if (!normalized || !comparisonColumns.includes(columnName)) {
      return "neutral";
    }
    return normalizedSourceValues.has(normalized) ? "match" : "miss";
  };

  return (
  <Card
    variant="outlined"
    sx={{
      borderLeft: 4,
      borderColor:
        rec.rank === 1 ? "success.main" : rec.rank === 2 ? "warning.main" : "grey.400",
    }}
  >
    <CardContent sx={{ py: 1.5, "&:last-child": { pb: 1.5 } }}>
      {/* Header: #N TableName | score + values button */}
      <Stack direction="row" justifyContent="space-between" alignItems="center" mb={0.5}>
        <Stack direction="row" spacing={0.75} alignItems="center">
          <Chip
            label={`#${rec.rank}`}
            size="small"
            color={rec.rank === 1 ? "success" : rec.rank === 2 ? "warning" : "default"}
            sx={{ fontWeight: 700, fontSize: 11, height: 20, "& .MuiChip-label": { px: 0.75 } }}
          />
          <Typography variant="subtitle2" fontWeight={600}>
            {rec.mapping_table}
          </Typography>
        </Stack>
        <Stack direction="row" spacing={1} alignItems="center">
          <Typography variant="subtitle1" color="primary" fontWeight={700}>
            {formatScorePercent(rec.score)}
          </Typography>
          <Stack spacing={0.5} alignItems="flex-end">
            <Button
              size="small"
              variant="outlined"
              startIcon={valuesLoading ? <CircularProgress size={12} /> : undefined}
              onClick={handleExpand}
              sx={{ fontSize: 11, py: 0.3, px: 1 }}
            >
              {expanded ? t('mapping_results.hide') : t('mapping_results.values')}
            </Button>
            {expanded && (
              <Button
                size="small"
                variant="outlined"
                color="secondary"
                startIcon={<DownloadIcon sx={{ fontSize: 14 }} />}
                disabled={!exportReady}
                onClick={handleExport}
                sx={{ fontSize: 11, py: 0.3, px: 1 }}
              >
                {t('mapping_results.export', { defaultValue: 'Export' })}
              </Button>
            )}
          </Stack>
        </Stack>
      </Stack>

      {/* Compact top-3 features */}
      <CompactFeatureList features={rec.features as unknown as Record<string, number>} />

      {/* Feedback row */}
      {onFeedback && (
        <Box sx={{ mt: 1 }}>
          <Stack direction="row" spacing={0.5} alignItems="center" flexWrap="wrap">
            <Typography variant="caption" color="text.secondary" sx={{ mr: 0.5 }}>
              {t('mapping_results.feedbackLabel')}
            </Typography>
            {feedbackAction ? (
              <Chip
                size="small"
                label={
                  feedbackAction === "accept"
                    ? t('mapping_results.accepted')
                    : feedbackAction === "reject"
                    ? t('mapping_results.rejected')
                    : t('mapping_results.corrected')
                }
                color={
                  feedbackAction === "accept"
                    ? "success"
                    : feedbackAction === "reject"
                    ? "error"
                    : "warning"
                }
              />
            ) : correcting ? (
              <Stack direction="row" spacing={0.5} alignItems="center" sx={{ flexWrap: "nowrap" }}>
                <TextField
                  size="small"
                  placeholder={t('mapping_results.correctPlaceholder', { defaultValue: 'Feedback / Korrektur…' })}
                  value={correctedMt}
                  onChange={(e) => setCorrectedMt(e.target.value)}
                  sx={feedbackInputSx}
                />
                <Button
                  size="small"
                  variant="contained"
                  disabled={!correctedMt.trim()}
                  onClick={() => {
                    onFeedback("correct", correctedMt.trim(), noteDraft || undefined);
                    setCorrecting(false);
                    setCorrectedMt("");
                    setNoteOpen(false);
                    setNoteDraft("");
                  }}
                  sx={{ fontSize: 11, py: 0.3 }}
                >
                  {t('mapping_results.send')}
                </Button>
                <IconButton size="small" onClick={() => { setCorrecting(false); setCorrectedMt(""); }}>
                  <CancelIcon sx={{ fontSize: 16 }} />
                </IconButton>
              </Stack>
            ) : (
              <>
                <Tooltip title={t('mapping_results.acceptTooltip')}>
                  <IconButton size="small" color="success" onClick={() => { onFeedback("accept", undefined, noteDraft || undefined); setNoteOpen(false); setNoteDraft(""); }}>
                    <CheckCircleOutlineIcon sx={{ fontSize: 16 }} />
                  </IconButton>
                </Tooltip>
                <Tooltip title={t('mapping_results.rejectTooltip')}>
                  <IconButton size="small" color="error" onClick={() => { onFeedback("reject", undefined, noteDraft || undefined); setNoteOpen(false); setNoteDraft(""); }}>
                    <CancelIcon sx={{ fontSize: 16 }} />
                  </IconButton>
                </Tooltip>
                <Tooltip title={t('mapping_results.correctTooltip')}>
                  <IconButton size="small" color="warning" onClick={() => setCorrecting(true)}>
                    <EditIcon sx={{ fontSize: 16 }} />
                  </IconButton>
                </Tooltip>
              </>
            )}
          </Stack>
          {/* Post-action note field */}
          {feedbackAction && onFeedback && !noteSent && (
            <Box sx={{ mt: 0.5 }}>
              {noteOpen ? (
                <Stack direction="row" spacing={0.5} alignItems="center" sx={{ flexWrap: "nowrap" }}>
                  <TextField
                    size="small"
                    autoFocus
                    placeholder={t('mapping_results.notePlaceholder', { defaultValue: 'Anmerkung…' })}
                    value={noteDraft}
                    onChange={(e) => setNoteDraft(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" && noteDraft.trim()) {
                        onFeedback(feedbackAction as any, undefined, noteDraft.trim());
                        setNoteSent(true);
                        setNoteOpen(false);
                      }
                    }}
                    sx={{
                      ...feedbackInputSx,
                      width: 220,
                    }}
                  />
                  <Button
                    size="small"
                    disabled={!noteDraft.trim()}
                    onClick={() => { onFeedback(feedbackAction as any, undefined, noteDraft.trim()); setNoteSent(true); setNoteOpen(false); }}
                    sx={{ fontSize: 11, py: 0.2, minWidth: 0, px: 1 }}
                  >
                    OK
                  </Button>
                  <IconButton size="small" onClick={() => setNoteOpen(false)}>
                    <CancelIcon sx={{ fontSize: 14 }} />
                  </IconButton>
                </Stack>
              ) : (
                <Typography
                  variant="caption"
                  sx={{ cursor: "pointer", color: "text.disabled", fontSize: 10, "&:hover": { color: "text.secondary" } }}
                  onClick={() => setNoteOpen(true)}
                >
                  + {t('mapping_results.addNote', { defaultValue: 'Anmerkung hinzufügen' })}
                </Typography>
              )}
            </Box>
          )}
          {feedbackAction && noteSent && (
            <Typography variant="caption" sx={{ fontSize: 10, color: "text.disabled", fontStyle: "italic", display: "block", mt: 0.3 }}>
              {t('mapping_results.noteSaved', { defaultValue: 'Anmerkung gespeichert' })}
            </Typography>
          )}
        </Box>
      )}

      {/* Expandable MT table contents */}
      {expanded && (
        <Box sx={{ mt: 1.5 }}>
          <Divider sx={{ mb: 1 }} />
          {sourceColumnValuesLoading && (
            <Stack direction="row" spacing={1} alignItems="center" sx={{ mb: 1 }}>
              <CircularProgress size={14} />
              <Typography variant="caption" color="text.secondary">
                {t('mapping_results.loadingSourceValues', { defaultValue: 'Lade Distinct-Values der Quellspalte …' })}
              </Typography>
            </Stack>
          )}
          {!sourceColumnValuesLoading && sourceColumnValues && sourceColumnValues.length > 0 && (
            <Box sx={{ mb: 1.25 }}>
              <Typography variant="caption" color="text.secondary" sx={{ display: 'block', mb: 0.5 }}>
                {t('mapping_results.matchSummary', {
                  defaultValue: '{{matched}} von {{total}} Distinct-Values aus {{column}} sind in der Mapping-Tabelle vorhanden.',
                  matched: matchedDisplayValues.length,
                  total: sourceColumnValues.length,
                  column: sourceColumnName,
                })}
              </Typography>
              <Accordion
                disableGutters
                expanded={showMatchedValues}
                onChange={(_, expandedState) => setShowMatchedValues(expandedState)}
                sx={{ mb: 1, boxShadow: 'none', border: '1px solid', borderColor: 'success.light', borderRadius: 1 }}
              >
                <AccordionSummary expandIcon={<ExpandMoreIcon />}>
                  <Typography variant="caption" fontWeight={600} color="success.dark">
                    {t('mapping_results.matchedValuesHeader', {
                      defaultValue: 'Vorhandene Werte in der Mapping-Tabelle ({{count}})',
                      count: matchedDisplayValues.length,
                    })}
                  </Typography>
                </AccordionSummary>
                <AccordionDetails>
                  {matchedDisplayValues.length > DISPLAY_VALUE_LIMIT && (
                    <Typography variant="caption" color="text.secondary" sx={{ display: 'block', mb: 0.75 }}>
                      {t('mapping_results.distinctValuesPreviewLimit', {
                        defaultValue: 'Zeige erste {{shown}} von {{total}} Werten.',
                        shown: DISPLAY_VALUE_LIMIT,
                        total: matchedDisplayValues.length,
                      })}
                    </Typography>
                  )}
                  <Stack direction="row" spacing={0.5} flexWrap="wrap">
                    {displayedMatchedValues.map((value) => (
                      <Chip
                        key={`matched-${value}`}
                        size="small"
                        label={value}
                        color="success"
                        variant="filled"
                        sx={{ mb: 0.5 }}
                      />
                    ))}
                  </Stack>
                </AccordionDetails>
              </Accordion>
              {unmatchedDisplayValues.length > 0 && (
                <Accordion
                  disableGutters
                  expanded={showUnmatchedValues}
                  onChange={(_, expandedState) => setShowUnmatchedValues(expandedState)}
                  sx={{ boxShadow: 'none', border: '1px solid', borderColor: 'warning.light', borderRadius: 1 }}
                >
                  <AccordionSummary expandIcon={<ExpandMoreIcon />}>
                    <Typography variant="caption" fontWeight={600} color="warning.dark">
                      {t('mapping_results.unmatchedValuesHeader', {
                        defaultValue: 'Nicht enthaltene Fact-Werte ({{count}})',
                        count: unmatchedDisplayValues.length,
                      })}
                    </Typography>
                  </AccordionSummary>
                  <AccordionDetails>
                    {unmatchedDisplayValues.length > DISPLAY_VALUE_LIMIT && (
                      <Typography variant="caption" color="text.secondary" sx={{ display: 'block', mb: 0.75 }}>
                        {t('mapping_results.distinctValuesPreviewLimit', {
                          defaultValue: 'Zeige erste {{shown}} von {{total}} Werten.',
                          shown: DISPLAY_VALUE_LIMIT,
                          total: unmatchedDisplayValues.length,
                        })}
                      </Typography>
                    )}
                    <Stack direction="row" spacing={0.5} flexWrap="wrap">
                      {displayedUnmatchedValues.map((value) => (
                        <Chip
                          key={`unmatched-${value}`}
                          size="small"
                          label={value}
                          color="warning"
                          variant="filled"
                          sx={{ mb: 0.5 }}
                        />
                      ))}
                    </Stack>
                  </AccordionDetails>
                </Accordion>
              )}
            </Box>
          )}
          {valuesLoading && (
            <Stack direction="row" spacing={1} alignItems="center">
              <CircularProgress size={14} />
              <Typography variant="caption" color="text.secondary">{t('mapping_results.loadingTable')}</Typography>
            </Stack>
          )}
          {!valuesLoading && values === null && (
            <Alert severity="warning" sx={{ py: 0.5 }}>
              <Typography variant="caption">{t('mapping_results.tableLoadError')}</Typography>
            </Alert>
          )}
          {!valuesLoading && values && values.rows.length > 0 && (
            <>
              <Typography variant="caption" color="text.secondary" sx={{ mb: 0.5, display: "block" }}>
                {t('mapping_results.rowsSummary', { total: values.total_rows, shown: values.rows.length })}
              </Typography>
              <Stack direction="row" spacing={0.75} alignItems="center" flexWrap="wrap" sx={{ mb: 0.75 }}>
                <Chip
                  size="small"
                  label={t('mapping_results.tableLegendMatched', { defaultValue: 'Treffer in Source-Values' })}
                  sx={{ backgroundColor: 'rgba(46, 125, 50, 0.18)', color: 'success.dark', fontWeight: 600 }}
                />
                <Chip
                  size="small"
                  label={t('mapping_results.tableLegendUnmatched', { defaultValue: 'Wert nicht in Source-Values' })}
                    sx={{ backgroundColor: 'rgba(237, 108, 2, 0.14)', color: 'warning.dark', fontWeight: 600 }}
                />
              </Stack>
              <TableContainer sx={{ maxHeight: 220, border: "1px solid", borderColor: "divider", borderRadius: 1 }}>
                <Table size="small" stickyHeader>
                  <TableHead>
                    <TableRow>
                      {values.columns.map((col) => (
                        <TableCell key={col} sx={{ fontWeight: 600, fontSize: 11, py: 0.5, whiteSpace: "nowrap" }}>
                          {col}
                        </TableCell>
                      ))}
                    </TableRow>
                  </TableHead>
                  <TableBody>
                    {values.rows.map((row, i) => (
                      (() => {
                        const rowHasMatch = comparisonColumns.some((col) => getCellMatchState(col, row[col]) === 'match');
                        return (
                      <TableRow key={i} hover>
                        {values.columns.map((col) => (
                          (() => {
                            const cellState = getCellMatchState(col, row[col]);
                            return (
                          <TableCell
                            key={col}
                            sx={{
                              fontSize: 11,
                              py: 0.4,
                              maxWidth: 180,
                              overflow: "hidden",
                              textOverflow: "ellipsis",
                              whiteSpace: "nowrap",
                              backgroundColor:
                                rowHasMatch
                                  ? 'rgba(46, 125, 50, 0.18)'
                                  : cellState === 'match'
                                  ? 'rgba(46, 125, 50, 0.18)'
                                  : cellState === 'miss'
                                  ? 'rgba(237, 108, 2, 0.14)'
                                  : undefined,
                              color:
                                rowHasMatch
                                  ? 'success.dark'
                                  : cellState === 'match'
                                  ? 'success.dark'
                                  : cellState === 'miss'
                                  ? 'warning.dark'
                                  : 'inherit',
                              fontWeight: rowHasMatch || cellState !== 'neutral' ? 700 : 400,
                            }}
                          >
                            {String(row[col] ?? "")}
                          </TableCell>
                            );
                          })()
                        ))}
                      </TableRow>
                        );
                      })()
                    ))}
                  </TableBody>
                </Table>
              </TableContainer>
            </>
          )}
        </Box>
      )}
    </CardContent>
  </Card>
  );
};

const MappingResults: React.FC<Props> = ({
  columnRecommendations,
  typeRecommendations,
  primaryType,
  mtValuesCache = {},
  mtValuesLoading = {},
  columnValuesCache = {},
  columnValuesLoading = {},
  onLoadMtValues,
  onLoadColumnValues,
  onFeedback,
  feedbackProcessed = {},
  onTypeFeedback,
  onColumnFeedback,
  dimension = "",
  transactionalTable = "",
}) => {
  const { t } = useTranslation();
  const defaultType = primaryType || typeRecommendations.find((tr) => tr.type_rank === 1)?.mapping_type || "mapping_table";
  const [selectedType, setSelectedType] = useState<string>(defaultType);

  useEffect(() => {
    setSelectedType(defaultType);
  }, [defaultType]);

  return (
    <Box>
      {/* ── Type selector tabs ── */}
      {typeRecommendations.length > 1 && (
        <Stack direction="row" spacing={1} flexWrap="wrap" sx={{ mb: 2.5 }}>
          {typeRecommendations.map((tr) => {
            const isSelected = tr.mapping_type === selectedType;
            const isPrimary = tr.type_rank === 1;
            return (
              <Chip
                key={tr.mapping_type}
                onClick={() => setSelectedType(tr.mapping_type)}
                label={
                  <Stack direction="row" alignItems="center" spacing={0.5}>
                    {isPrimary && <EmojiEventsIcon sx={{ fontSize: 13 }} />}
                    <span>{`${t(`mapping_results.types.${tr.mapping_type}`, { defaultValue: tr.mapping_type })} — ${formatScorePercent(tr.type_score)}`}</span>
                  </Stack>
                }
                size="small"
                color={
                  isSelected
                    ? typeColors[tr.mapping_type] ?? "primary"
                    : "default"
                }
                variant={isSelected ? "filled" : "outlined"}
                sx={{ cursor: "pointer", fontWeight: isSelected ? 600 : 400 }}
              />
            );
          })}
        </Stack>
      )}

      <Divider sx={{ mb: 2.5 }} />

      {/* ── Content for selected type ── */}

      {/* Derivation Logic */}
      {selectedType === "derivation" && (() => {
        const tr = typeRecommendations.find((t) => t.mapping_type === "derivation");
        const items = tr?.derivation_suggestions ?? [];
        if (items.length === 0) {
          return <Alert severity="info">Keine Derivation-Logik für diese Kombination gefunden.</Alert>;
        }
        return (
          <Stack spacing={2}>
            {items.map((d, idx) => (
              <Card key={idx} variant="outlined" sx={{ borderLeft: 4, borderColor: idx === 0 ? "success.main" : "grey.400" }}>
                <CardContent sx={{ py: 1.5, "&:last-child": { pb: 1.5 } }}>
                  <Stack direction="row" justifyContent="space-between" alignItems="center" mb={0.5}>
                    <Stack direction="row" spacing={1} alignItems="center">
                      {idx === 0 && <EmojiEventsIcon color="success" fontSize="small" />}
                      <Typography variant="subtitle2" fontWeight={600}>
                        {d.transactional_data_table_name || d.dimension}
                      </Typography>
                      <Chip
                        size="small"
                        label={d.match_type === "exact" ? "Exakt" : d.match_type === "dimension_transfer" ? "Dimensionübertrag" : "Semantisch"}
                        color={d.match_type === "exact" ? "success" : "default"}
                      />
                    </Stack>
                    <Typography variant="h6" color="primary" fontWeight={700}>
                      {formatScorePercent(d.score)}
                    </Typography>
                  </Stack>
                  {d.derivation_logic && (
                    <Typography variant="body2" color="text.secondary" sx={{ mb: 0.5 }}>
                      <strong>Logik:</strong> {d.derivation_logic}
                    </Typography>
                  )}
                  {d.derivation_logic_code && (
                    <Box sx={{ fontFamily: "monospace", fontSize: "0.75rem", bgcolor: "grey.100", borderRadius: 1, p: 1, mt: 0.5 }}>
                      {d.derivation_logic_code}
                    </Box>
                  )}
                  {d.mapping_input_parameter && (
                    <Typography variant="caption" color="text.secondary">
                      Eingabespalten: {d.mapping_input_parameter}
                    </Typography>
                  )}
                </CardContent>
              </Card>
            ))}
          </Stack>
        );
      })()}

      {/* Defined Value */}
      {selectedType === "defined_value" && (() => {
        const tr = typeRecommendations.find((t) => t.mapping_type === "defined_value");
        const items = tr?.defined_value_suggestions ?? [];
        if (items.length === 0) {
          return <Alert severity="info">Keine Defined-Value-Einträge für diese Kombination gefunden.</Alert>;
        }
        return (
          <Stack spacing={2}>
            {items.map((d, idx) => (
              <Card key={idx} variant="outlined" sx={{ borderLeft: 4, borderColor: idx === 0 ? "success.main" : "grey.400" }}>
                <CardContent sx={{ py: 1.5, "&:last-child": { pb: 1.5 } }}>
                  <Stack direction="row" justifyContent="space-between" alignItems="center" mb={0.5}>
                    <Stack direction="row" spacing={1} alignItems="center">
                      {idx === 0 && <EmojiEventsIcon color="success" fontSize="small" />}
                      <Typography variant="subtitle2" fontWeight={600}>
                        {d.transactional_data_table_name || d.dimension}
                      </Typography>
                      <Chip
                        size="small"
                        label={d.match_type === "exact" ? "Exakt" : d.match_type === "dimension_transfer" ? "Dimensionübertrag" : "Semantisch"}
                        color={d.match_type === "exact" ? "success" : "default"}
                      />
                    </Stack>
                    <Typography variant="h6" color="primary" fontWeight={700}>
                      {formatScorePercent(d.score)}
                    </Typography>
                  </Stack>
                  {d.defined_values && (
                    <Typography variant="body2" color="text.secondary">
                      <strong>Werte:</strong> {d.defined_values}
                    </Typography>
                  )}
                </CardContent>
              </Card>
            ))}
          </Stack>
        );
      })()}

      {/* Mapping Table → column recommendations */}
      {selectedType === "mapping_table" && (
      <Stack spacing={2}>
        {columnRecommendations.map((col) => (
          <Accordion
            key={col.column_name}
            defaultExpanded={col.column_rank === 1}
            variant="outlined"
            sx={{
              borderLeft: 4,
              borderColor:
                col.is_exact_match
                  ? "primary.main"
                  : col.column_rank === 1
                  ? "success.main"
                  : col.column_rank === 2
                  ? "warning.main"
                  : "grey.400",
            }}
          >
            <AccordionSummary expandIcon={<ExpandMoreIcon />}>
              <Stack direction="row" spacing={1.5} alignItems="center" sx={{ width: "100%" }}>
                <ListAltIcon color="action" fontSize="small" />
                {col.is_exact_match
                  ? <VerifiedIcon color="primary" fontSize="small" />
                  : col.column_rank === 1 && <EmojiEventsIcon color="success" fontSize="small" />}
                <Typography variant="subtitle1" fontWeight={600}>
                  {col.column_name}
                </Typography>
                {col.is_exact_match ? (
                  <Chip
                    label="Bekannt"
                    size="small"
                    color="primary"
                    icon={<VerifiedIcon />}
                  />
                ) : (
                  <Chip
                    label={t('mapping_results.columnRank', { rank: col.column_rank })}
                    size="small"
                    color={col.column_rank === 1 ? "success" : col.column_rank === 2 ? "warning" : "default"}
                  />
                )}
                <Box sx={{ flex: 1 }} />
                {/* Column-level feedback buttons */}
                {onColumnFeedback && (() => {
                  const colKey = `column::${col.column_name}::${dimension}`;
                  const colDone = feedbackProcessed[colKey];
                  return colDone ? (
                    <Chip
                      size="small"
                      label={colDone === "column_confirmed" ? t('mapping_results.columnConfirmed') : t('mapping_results.columnRejected')}
                      color={colDone === "column_confirmed" ? "success" : "error"}
                      sx={{ mr: 1 }}
                    />
                  ) : (
                    <Stack direction="row" spacing={0.2} sx={{ mr: 1 }} onClick={(e) => e.stopPropagation()}>
                      <Tooltip title={t('mapping_results.columnCorrectTooltip')}>
                        <IconButton size="small" color="success" onClick={() => onColumnFeedback(col.column_name, true)}>
                          <CheckCircleOutlineIcon sx={{ fontSize: 16 }} />
                        </IconButton>
                      </Tooltip>
                      <Tooltip title={t('mapping_results.columnWrongTooltip')}>
                        <IconButton size="small" color="error" onClick={() => onColumnFeedback(col.column_name, false)}>
                          <CancelIcon sx={{ fontSize: 16 }} />
                        </IconButton>
                      </Tooltip>
                    </Stack>
                  );
                })()}
                <Stack alignItems="flex-end" spacing={0.1} sx={{ mr: 2 }}>
                  <Typography variant="subtitle1" color="primary" fontWeight={700}>
                    {col.is_exact_match ? "100%" : formatScorePercent(col.column_score)}
                  </Typography>
                  {!col.is_exact_match && (
                    <Typography variant="caption" color="text.secondary">
                      {col.column_rank === 1
                        ? t('mapping_results.scoreBest', { defaultValue: 'Beste Übereinstimmung' })
                        : null}
                    </Typography>
                  )}
                </Stack>
              </Stack>
            </AccordionSummary>
            <AccordionDetails>
              {col.is_exact_match ? (
                <Alert severity="info" icon={<VerifiedIcon fontSize="inherit" />} sx={{ mb: 2, py: 0.5 }}>
                  Diese Spalte ist bereits als Quellspalte für diese Dimension in der Overview-Tabelle bekannt.
                </Alert>
              ) : (
                <>
                  <Typography variant="caption" color="text.secondary" fontWeight={600} sx={{ mb: 0.5, display: "block" }}>
                    {t('mapping_results.columnAffinity')}
                  </Typography>
                  <Box sx={{ mb: 2 }}>
                    <CompactFeatureList features={col.column_features as unknown as Record<string, number>} />
                  </Box>
                </>
              )}

              <Stack direction="row" spacing={0.5} alignItems="center" mb={1}>
                <GridOnIcon color="action" fontSize="small" />
                <Typography variant="caption" color="text.secondary" fontWeight={600}>
                  {t('mapping_results.recommendedTables')}
                </Typography>
              </Stack>
              <Stack spacing={1}>
                {col.mapping_tables.map((mt) => {
                  const handleMtFeedback = onFeedback
                    ? (action: "accept" | "reject" | "correct", corrected?: string, note?: string) => {
                        onFeedback(col.column_name, mt.mapping_table, action, corrected, note);
                        if (action === "accept") {
                          col.mapping_tables
                            .filter((other) => other.mapping_table !== mt.mapping_table)
                            .forEach((other) =>
                              onFeedback(col.column_name, other.mapping_table, "reject")
                            );
                        }
                      }
                    : undefined;
                  return (
                  <MTCard
                    key={mt.mapping_table}
                    rec={mt}
                    transactionalTable={transactionalTable}
                    values={mtValuesCache[mt.mapping_table]}
                    valuesLoading={!!mtValuesLoading[mt.mapping_table]}
                    onLoadValues={onLoadMtValues ? () => onLoadMtValues(mt.mapping_table) : undefined}
                    sourceColumnName={col.column_name}
                    sourceColumnValues={columnValuesCache[`${transactionalTable}::${col.column_name}`]}
                    sourceColumnValuesLoading={!!columnValuesLoading[`${transactionalTable}::${col.column_name}`]}
                    onLoadSourceColumnValues={
                      onLoadColumnValues && transactionalTable
                        ? () => onLoadColumnValues(transactionalTable, col.column_name)
                        : undefined
                    }
                    onFeedback={handleMtFeedback}
                    feedbackAction={feedbackProcessed[`${col.column_name}::${mt.mapping_table}`]}
                  />
                  );
                })}
              </Stack>
            </AccordionDetails>
          </Accordion>
        ))}
      </Stack>
      )}
    </Box>
  );
};

export default MappingResults;
