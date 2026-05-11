import React, { useEffect, useState } from "react";

import CancelIcon from "@mui/icons-material/Cancel";
import CheckCircleIcon from "@mui/icons-material/CheckCircle";
import EditIcon from "@mui/icons-material/Edit";
import EmojiEventsIcon from "@mui/icons-material/EmojiEvents";
import KeyboardArrowDownIcon from "@mui/icons-material/KeyboardArrowDown";
import KeyboardArrowRightIcon from "@mui/icons-material/KeyboardArrowRight";
import SendIcon from "@mui/icons-material/Send";
import {
  Alert,
  Box,
  Card,
  CardContent,
  Chip,
  Divider,
  IconButton,
  Paper,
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
import { useTranslation } from "react-i18next";

import { fetchFeedback, sendFeedback } from "../../../features/mapping/mappingSlice";
import { useAppDispatch, useAppSelector } from "../../../store/store";

const scoreColor = (score: number) => {
  if (score >= 0.8) return "success" as const;
  if (score >= 0.5) return "warning" as const;
  return "error" as const;
};

const typeColors: Record<string, "success" | "warning" | "info" | "primary"> = {
  mapping_table: "success",
  derivation: "warning",
  defined_value: "info",
};

const feedbackInputSx = {
  width: 220,
  maxWidth: "100%",
  "& .MuiInputBase-root": {
    height: 32,
    borderRadius: 1.5,
    backgroundColor: "background.paper",
  },
  "& .MuiInputBase-input": {
    boxSizing: "border-box",
    height: 32,
    padding: "0 10px",
    fontSize: 12,
  },
};

interface FeedbackCellProps {
  done: boolean;
  editing: boolean;
  correctionValue: string;
  onCorrectionChange: (val: string) => void;
  onAccept: () => void;
  onReject: () => void;
  onEditStart: () => void;
  onEditCancel: () => void;
  onCorrect: () => void;
}

const FeedbackCell: React.FC<FeedbackCellProps> = ({
  done,
  editing,
  correctionValue,
  onCorrectionChange,
  onAccept,
  onReject,
  onEditStart,
  onEditCancel,
  onCorrect,
}) => {
  if (done) {
    return (
      <Typography variant="caption" color="text.secondary">
        Erledigt
      </Typography>
    );
  }
  if (editing) {
    return (
      <Stack direction="row" spacing={1} alignItems="center" sx={{ flexWrap: "nowrap" }}>
        <TextField
          size="small"
          placeholder="Korrekter Wert"
          value={correctionValue}
          onChange={(event) => onCorrectionChange(event.target.value)}
          sx={feedbackInputSx}
        />
        <Tooltip title="Senden">
          <span>
            <IconButton size="small" color="primary" onClick={onCorrect} disabled={!correctionValue}>
              <SendIcon fontSize="small" />
            </IconButton>
          </span>
        </Tooltip>
        <Tooltip title="Abbrechen">
          <IconButton size="small" onClick={onEditCancel}>
            <CancelIcon fontSize="small" />
          </IconButton>
        </Tooltip>
      </Stack>
    );
  }
  return (
    <Stack direction="row" spacing={0.5} justifyContent="center">
      <Tooltip title="Bestätigen">
        <IconButton size="small" color="success" onClick={onAccept}>
          <CheckCircleIcon fontSize="small" />
        </IconButton>
      </Tooltip>
      <Tooltip title="Ablehnen">
        <IconButton size="small" color="error" onClick={onReject}>
          <CancelIcon fontSize="small" />
        </IconButton>
      </Tooltip>
      <Tooltip title="Korrigieren">
        <IconButton size="small" color="info" onClick={onEditStart}>
          <EditIcon fontSize="small" />
        </IconButton>
      </Tooltip>
    </Stack>
  );
};

const SuggestionsTable: React.FC = () => {
  const { t } = useTranslation();
  const dispatch = useAppDispatch();
  const { suggestions, modelVersion, lastRequestContext, typeRecommendations, primaryType } = useAppSelector(
    (state) => state.mapping
  );
  const userId = useAppSelector((state) => state.user.id) || "anonymous";

  const [corrections, setCorrections] = useState<Record<string, string>>({});
  const [editingKey, setEditingKey] = useState<string | null>(null);
  const [processed, setProcessed] = useState<Set<string>>(new Set());
  const [expanded, setExpanded] = useState<Set<string>>(new Set());
  const [selectedType, setSelectedType] = useState<string>(
    primaryType || typeRecommendations.find((recommendation) => recommendation.type_rank === 1)?.mapping_type || "mapping_table"
  );

  useEffect(() => {
    setSelectedType(
      primaryType || typeRecommendations.find((recommendation) => recommendation.type_rank === 1)?.mapping_type || "mapping_table"
    );
  }, [primaryType, typeRecommendations]);

  if (suggestions.length === 0 && typeRecommendations.length === 0) {
    return null;
  }

  const showsDirectTargetValues = primaryType === "mapping_table" && suggestions.length > 0;
  const resultTitle = showsDirectTargetValues
    ? t("value_mapping.targetValuesTitle", { defaultValue: "Target value suggestions" })
    : t("value_mapping.contextTitle", { defaultValue: "Mapping context" });

  const handleFeedback = async (
    sourceValue: string,
    targetValue: string,
    action: "accept" | "reject" | "correct",
    correctedValue?: string
  ) => {
    const key = `${sourceValue}::${targetValue}`;
    await dispatch(
      sendFeedback({
        source_value: sourceValue,
        suggested_target: targetValue,
        action,
        corrected_value: correctedValue,
        user_id: userId,
        mapping_table: lastRequestContext?.mapping_table,
        dimension: lastRequestContext?.dimension,
        source_column: lastRequestContext?.source_column,
      })
    );
    setProcessed((prev) => new Set(prev).add(key));
    setEditingKey(null);
    dispatch(fetchFeedback());
  };

  const toggleExpand = (sourceValue: string) => {
    setExpanded((prev) => {
      const next = new Set(prev);
      next.has(sourceValue) ? next.delete(sourceValue) : next.add(sourceValue);
      return next;
    });
  };

  const headerSx = {
    "& th": {
      backgroundColor: "grey.900",
      color: "common.white",
      fontWeight: 600,
      fontSize: "0.7rem",
      textTransform: "uppercase",
      letterSpacing: "0.07em",
      py: 1.5,
      borderBottom: "none",
    },
  };

  const populatedSuggestions = suggestions.filter((suggestion) => suggestion.candidates.length > 0);

  const renderDerivationContent = () => {
    const recommendation = typeRecommendations.find((item) => item.mapping_type === "derivation");
    const items = recommendation?.derivation_suggestions ?? [];
    if (items.length === 0) {
      return <Alert severity="info">Keine passende Derivation-Logik im Overview-Katalog gefunden.</Alert>;
    }
    return (
      <Stack spacing={2}>
        {items.map((item, index) => (
          <Card
            key={`${item.transactional_data_table_name}-${item.score}-${index}`}
            variant="outlined"
            sx={{ borderLeft: 4, borderColor: index === 0 ? "success.main" : "grey.400" }}
          >
            <CardContent sx={{ py: 1.5, "&:last-child": { pb: 1.5 } }}>
              <Stack direction="row" justifyContent="space-between" alignItems="center" mb={0.5}>
                <Stack direction="row" spacing={1} alignItems="center">
                  {index === 0 && <EmojiEventsIcon color="success" fontSize="small" />}
                  <Typography variant="subtitle2" fontWeight={600}>
                    {item.transactional_data_table_name || item.dimension}
                  </Typography>
                  <Chip
                    size="small"
                    label={item.match_type === "exact" ? "Exakt" : item.match_type === "dimension_transfer" ? "Dimensionübertrag" : "Semantisch"}
                    color={item.match_type === "exact" ? "success" : "default"}
                  />
                </Stack>
                <Typography variant="h6" color="primary" fontWeight={700}>
                  {(item.score * 100).toFixed(1)}%
                </Typography>
              </Stack>
              {item.derivation_logic && (
                <Typography variant="body2" color="text.secondary" sx={{ mb: 0.5 }}>
                  <strong>Logik:</strong> {item.derivation_logic}
                </Typography>
              )}
              {item.derivation_logic_code && (
                <Box
                  sx={{
                    fontFamily: "monospace",
                    fontSize: "0.75rem",
                    bgcolor: "grey.100",
                    borderRadius: 1,
                    p: 1,
                    mt: 0.5,
                  }}
                >
                  {item.derivation_logic_code}
                </Box>
              )}
              {item.mapping_input_parameter && (
                <Typography variant="caption" color="text.secondary">
                  Eingabespalten: {item.mapping_input_parameter}
                </Typography>
              )}
            </CardContent>
          </Card>
        ))}
      </Stack>
    );
  };

  const renderDefinedValueContent = () => {
    const recommendation = typeRecommendations.find((item) => item.mapping_type === "defined_value");
    const items = recommendation?.defined_value_suggestions ?? [];
    if (items.length === 0) {
      return <Alert severity="info">Keine passenden Defined-Value-Einträge im Overview-Katalog gefunden.</Alert>;
    }
    return (
      <Stack spacing={2}>
        {items.map((item, index) => (
          <Card
            key={`${item.transactional_data_table_name}-${item.score}-${index}`}
            variant="outlined"
            sx={{ borderLeft: 4, borderColor: index === 0 ? "success.main" : "grey.400" }}
          >
            <CardContent sx={{ py: 1.5, "&:last-child": { pb: 1.5 } }}>
              <Stack direction="row" justifyContent="space-between" alignItems="center" mb={0.5}>
                <Stack direction="row" spacing={1} alignItems="center">
                  {index === 0 && <EmojiEventsIcon color="success" fontSize="small" />}
                  <Typography variant="subtitle2" fontWeight={600}>
                    {item.transactional_data_table_name || item.dimension}
                  </Typography>
                  <Chip
                    size="small"
                    label={item.match_type === "exact" ? "Exakt" : item.match_type === "dimension_transfer" ? "Dimensionübertrag" : "Semantisch"}
                    color={item.match_type === "exact" ? "success" : "default"}
                  />
                </Stack>
                <Typography variant="h6" color="primary" fontWeight={700}>
                  {(item.score * 100).toFixed(1)}%
                </Typography>
              </Stack>
              {item.defined_values && (
                <Typography variant="body2" color="text.secondary">
                  <strong>Werte:</strong> {item.defined_values}
                </Typography>
              )}
            </CardContent>
          </Card>
        ))}
      </Stack>
    );
  };

  const renderMappingTableContent = () => {
    if (populatedSuggestions.length === 0) {
      return <Alert severity="info">Keine Value-Mapping-Vorschläge für den Mapping-Table-Pfad gefunden.</Alert>;
    }
    return (
      <TableContainer component={Paper} variant="outlined" sx={{ borderRadius: 2 }}>
        <Table size="small">
          <TableHead>
            <TableRow sx={headerSx}>
              <TableCell sx={{ width: 40 }} />
              <TableCell>Quellwert</TableCell>
              <TableCell>Bester Vorschlag</TableCell>
              <TableCell align="center">Score</TableCell>
              <TableCell align="center">Feedback</TableCell>
            </TableRow>
          </TableHead>
          <TableBody>
            {populatedSuggestions.map((suggestion) => {
              const top = suggestion.candidates[0];
              const rest = suggestion.candidates.slice(1);
              const isExpanded = expanded.has(suggestion.source_value);

              if (!top) {
                return null;
              }

              const topKey = `${suggestion.source_value}::${top.target_value}`;
              return (
                <React.Fragment key={suggestion.source_value}>
                  <TableRow
                    sx={{
                      opacity: processed.has(topKey) ? 0.45 : 1,
                      "&:hover": { backgroundColor: "action.hover" },
                      cursor: rest.length > 0 ? "pointer" : "default",
                    }}
                    onClick={() => rest.length > 0 && toggleExpand(suggestion.source_value)}
                  >
                    <TableCell sx={{ pr: 0, width: 40 }}>
                      {rest.length > 0 && (
                        <IconButton
                          size="small"
                          onClick={(event) => {
                            event.stopPropagation();
                            toggleExpand(suggestion.source_value);
                          }}
                        >
                          {isExpanded ? (
                            <KeyboardArrowDownIcon fontSize="small" />
                          ) : (
                            <KeyboardArrowRightIcon fontSize="small" />
                          )}
                        </IconButton>
                      )}
                    </TableCell>
                    <TableCell sx={{ fontFamily: "monospace", fontSize: "0.8rem" }}>{suggestion.source_value}</TableCell>
                    <TableCell sx={{ fontWeight: 500 }}>{top.target_value}</TableCell>
                    <TableCell align="center">
                      <Chip
                        label={`${(top.score * 100).toFixed(1)}%`}
                        color={scoreColor(top.score)}
                        size="small"
                        sx={{ borderRadius: 1, fontWeight: 600, minWidth: 56 }}
                      />
                    </TableCell>
                    <TableCell align="center" onClick={(event) => event.stopPropagation()}>
                      <FeedbackCell
                        done={processed.has(topKey)}
                        editing={editingKey === topKey}
                        correctionValue={corrections[topKey] || ""}
                        onCorrectionChange={(value) => setCorrections((prev) => ({ ...prev, [topKey]: value }))}
                        onAccept={() => handleFeedback(suggestion.source_value, top.target_value, "accept")}
                        onReject={() => handleFeedback(suggestion.source_value, top.target_value, "reject")}
                        onEditStart={() => setEditingKey(topKey)}
                        onEditCancel={() => setEditingKey(null)}
                        onCorrect={() =>
                          handleFeedback(suggestion.source_value, top.target_value, "correct", corrections[topKey])
                        }
                      />
                    </TableCell>
                  </TableRow>

                  {rest.map((candidate) => {
                    const key = `${suggestion.source_value}::${candidate.target_value}`;
                    return (
                      <TableRow
                        key={key}
                        sx={{
                          display: isExpanded ? "table-row" : "none",
                          opacity: processed.has(key) ? 0.45 : 1,
                          backgroundColor: "action.hover",
                          "&:hover": { backgroundColor: "action.selected" },
                        }}
                      >
                        <TableCell />
                        <TableCell />
                        <TableCell sx={{ fontWeight: 400, color: "text.secondary" }}>{candidate.target_value}</TableCell>
                        <TableCell align="center">
                          <Chip
                            label={`${(candidate.score * 100).toFixed(1)}%`}
                            color={scoreColor(candidate.score)}
                            size="small"
                            variant="outlined"
                            sx={{ borderRadius: 1, fontWeight: 500, minWidth: 56 }}
                          />
                        </TableCell>
                        <TableCell align="center">
                          <FeedbackCell
                            done={processed.has(key)}
                            editing={editingKey === key}
                            correctionValue={corrections[key] || ""}
                            onCorrectionChange={(value) => setCorrections((prev) => ({ ...prev, [key]: value }))}
                            onAccept={() => handleFeedback(suggestion.source_value, candidate.target_value, "accept")}
                            onReject={() => handleFeedback(suggestion.source_value, candidate.target_value, "reject")}
                            onEditStart={() => setEditingKey(key)}
                            onEditCancel={() => setEditingKey(null)}
                            onCorrect={() =>
                              handleFeedback(
                                suggestion.source_value,
                                candidate.target_value,
                                "correct",
                                corrections[key]
                              )
                            }
                          />
                        </TableCell>
                      </TableRow>
                    );
                  })}
                </React.Fragment>
              );
            })}
          </TableBody>
        </Table>
      </TableContainer>
    );
  };

  return (
    <Box sx={{ mt: 3 }}>
      <Stack direction="row" alignItems="center" spacing={1.5} sx={{ mb: 1.5 }}>
        <Typography variant="h6" sx={{ fontWeight: 600 }}>
          {resultTitle}
        </Typography>
        {modelVersion && (
          <Chip
            label={`Modell ${modelVersion.slice(0, 8)}`}
            size="small"
            variant="outlined"
            sx={{ borderRadius: 1, fontSize: "0.7rem" }}
          />
        )}
      </Stack>

      {primaryType !== "mapping_table" && (
        <Alert severity="info" sx={{ mb: 2 }}>
          {t("value_mapping.contextHint", {
            defaultValue:
              "No direct target-value ranking is shown for this result. The backend identified a different mapping path and therefore returns contextual guidance instead of ranked target values.",
          })}
        </Alert>
      )}

      {typeRecommendations.length > 0 && (
        <Stack direction="row" spacing={1} flexWrap="wrap" sx={{ mb: 2.5 }}>
          {typeRecommendations.map((recommendation) => {
            const isSelected = recommendation.mapping_type === selectedType;
            const isPrimary = recommendation.type_rank === 1;
            return (
              <Chip
                key={recommendation.mapping_type}
                onClick={() => setSelectedType(recommendation.mapping_type)}
                label={
                  <Stack direction="row" alignItems="center" spacing={0.5}>
                    {isPrimary && <EmojiEventsIcon sx={{ fontSize: 13 }} />}
                    <span>
                      {`${t(`mapping_results.types.${recommendation.mapping_type}`, {
                        defaultValue: recommendation.mapping_type,
                      })} — ${(recommendation.type_score * 100).toFixed(1)}%`}
                    </span>
                  </Stack>
                }
                size="small"
                color={isSelected ? typeColors[recommendation.mapping_type] ?? "primary" : "default"}
                variant={isSelected ? "filled" : "outlined"}
                sx={{ cursor: "pointer", fontWeight: isSelected ? 600 : 400 }}
              />
            );
          })}
        </Stack>
      )}

      <Divider sx={{ mb: 2.5 }} />

      {selectedType === "derivation" && renderDerivationContent()}
      {selectedType === "defined_value" && renderDefinedValueContent()}
      {selectedType === "mapping_table" && renderMappingTableContent()}
    </Box>
  );
};

export default SuggestionsTable;
