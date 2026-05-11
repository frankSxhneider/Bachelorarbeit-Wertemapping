import React, { useEffect, useMemo, useState } from "react";

import SearchIcon from "@mui/icons-material/Search";
import {
  Alert,
  Autocomplete,
  Button,
  Card,
  CardContent,
  Chip,
  CircularProgress,
  TextField,
  Typography,
} from "@mui/material";
import { useTranslation } from "react-i18next";

import {
  fetchColumns,
  fetchSuggestions,
  fetchAvailableDimensions,
  fetchAvailableTables,
  fetchTableColumnsForMapping,
} from "../../../features/mapping/mappingSlice";
import { useAppDispatch, useAppSelector } from "../../../store/store";
import ExplanationBox from "../../../ui/ExplanationBox";

const ScopeSelector: React.FC = () => {
  const { t, i18n } = useTranslation();
  const dispatch = useAppDispatch();
  const { availableTables, availableDimensions, tableColumns, loading, explanation, suggestions, typeRecommendations } = useAppSelector(
    (state) => state.mapping
  );

  const [selectedTable, setSelectedTable] = useState<string | null>(null);
  const [selectedColumn, setSelectedColumn] = useState<string | null>(null);
  const [selectedDimension, setSelectedDimension] = useState("");
  const [sourceValues, setSourceValues] = useState("");
  const [columnsLoading, setColumnsLoading] = useState(false);

  useEffect(() => {
    dispatch(fetchColumns());
    dispatch(fetchAvailableTables());
    dispatch(fetchAvailableDimensions());
  }, [dispatch]);

  const availableTableColumns = useMemo(() => {
    if (!selectedTable) {
      return [];
    }
    return (tableColumns[selectedTable] ?? []).filter((columnName) => !columnName.startsWith("cid_")).sort();
  }, [selectedTable, tableColumns]);

  useEffect(() => {
    let isActive = true;

    setSelectedColumn(null);

    if (!selectedTable) {
      setColumnsLoading(false);
      return () => {
        isActive = false;
      };
    }

    if (tableColumns[selectedTable]) {
      setColumnsLoading(false);
      return () => {
        isActive = false;
      };
    }

    setColumnsLoading(true);
    dispatch(fetchTableColumnsForMapping(selectedTable)).finally(() => {
      if (isActive) {
        setColumnsLoading(false);
      }
    });

    return () => {
      isActive = false;
    };
  }, [dispatch, selectedTable, tableColumns]);

  const handleSubmit = () => {
    const values = sourceValues
      .split("\n")
      .map((value) => value.trim())
      .filter(Boolean);
    if (!values.length || !selectedTable || !selectedColumn || !selectedDimension.trim()) {
      return;
    }

    dispatch(
      fetchSuggestions({
        source_values: values,
        dimension: selectedDimension,
        source_column_name: selectedColumn,
        transactional_table_name: selectedTable,
        language: i18n.language.startsWith("en") ? "en" : "de",
      })
    );
  };

  const canSubmit = !loading && !!selectedTable && !!selectedColumn && selectedDimension.trim().length > 0 && sourceValues.trim().length > 0;
  const hasResults = suggestions.length > 0 || typeRecommendations.length > 0;

  return (
    <Card
      variant="outlined"
      sx={{
        borderRadius: 2,
        borderLeft: 4,
        borderLeftColor: "primary.main",
        mb: 3,
        boxShadow: "none",
      }}
    >
      <CardContent sx={{ p: 3 }}>
        <Typography variant="overline" sx={{ color: "text.secondary", letterSpacing: "0.1em", fontWeight: 600 }}>
          Konfiguration
        </Typography>
        <Typography variant="h6" sx={{ mt: 0.5, mb: 2.5, fontWeight: 600 }}>
          Quellkontext &amp; Quellwerte
        </Typography>

        <Autocomplete
          options={availableTables}
          value={selectedTable}
          onChange={(_, value) => setSelectedTable(value)}
          renderInput={(params) => (
            <TextField
              {...params}
              label={t("mt_matching.tableLabel", { defaultValue: "Transaktionale Tabelle" })}
              size="small"
              sx={{ "& .MuiOutlinedInput-root": { borderRadius: 1.5 } }}
            />
          )}
          sx={{ mb: 2 }}
        />

        <Autocomplete
          options={availableTableColumns}
          value={selectedColumn}
          onChange={(_, value) => setSelectedColumn(value)}
          loading={columnsLoading}
          loadingText={t("common.loading", { defaultValue: "Loading..." })}
          noOptionsText={
            !selectedTable
              ? t("mt_matching.columnPlaceholderNoTable", { defaultValue: "Zuerst Tabelle auswahlen" })
              : columnsLoading
              ? t("common.loading", { defaultValue: "Loading..." })
              : t("common.noData", { defaultValue: "No options" })
          }
          renderInput={(params) => (
            <TextField
              {...params}
              label={t("value_mapping.sourceColumnLabel", { defaultValue: "Quellspalte" })}
              required
              size="small"
              InputProps={{
                ...params.InputProps,
                endAdornment: (
                  <>
                    {columnsLoading ? <CircularProgress size={16} /> : null}
                    {params.InputProps.endAdornment}
                  </>
                ),
              }}
              sx={{ "& .MuiOutlinedInput-root": { borderRadius: 1.5 } }}
            />
          )}
          disabled={!selectedTable}
          sx={{ mb: 2 }}
        />

        <Autocomplete
          freeSolo
          options={availableDimensions}
          value={selectedDimension || null}
          onChange={(_, value) => setSelectedDimension(value ?? "")}
          onInputChange={(_, value, reason) => {
            if (reason === "input") {
              setSelectedDimension(value);
            }
          }}
          renderInput={(params) => (
            <TextField
              {...params}
              label={t("mt_matching.dimensionLabel", { defaultValue: "Dimension" })}
              placeholder={t("mt_matching.dimensionPlaceholder", { defaultValue: "Dimension auswählen oder eingeben …" })}
              required
              size="small"
              sx={{ "& .MuiOutlinedInput-root": { borderRadius: 1.5 } }}
            />
          )}
          sx={{ mb: 2 }}
        />

        <TextField
          label="Quellwerte (ein Wert pro Zeile)"
          required
          multiline
          rows={4}
          fullWidth
          value={sourceValues}
          onChange={(event) => setSourceValues(event.target.value)}
          placeholder={"PA_1234\nXY_999"}
          sx={{ mb: 2.5 }}
          InputProps={{
            sx: { borderRadius: 1.5, fontFamily: "monospace", fontSize: "0.875rem" },
          }}
        />

        <Button
          variant="contained"
          size="large"
          onClick={handleSubmit}
          disabled={!canSubmit}
          startIcon={loading ? <CircularProgress size={18} color="inherit" /> : <SearchIcon />}
          sx={{
            borderRadius: 1.5,
            px: 4,
            textTransform: "none",
            fontWeight: 600,
            fontSize: "0.95rem",
            boxShadow: "none",
            "&:hover": { boxShadow: "none" },
          }}
        >
          {loading
            ? t("mt_matching.generateBtn", { defaultValue: "Berechne…" })
            : t("mt_matching.generateBtn", { defaultValue: "Vorschläge generieren" })}
        </Button>

        {loading && (
          <Alert severity="info" sx={{ mt: 2 }} icon={<CircularProgress size={16} />}>
            <Typography variant="body2" color="text.secondary">
              {t("mt_matching.loadingExplanation", { defaultValue: "KI-Erklärung wird generiert …" })}
            </Typography>
          </Alert>
        )}

        {!loading && (explanation || hasResults) && (
          <Alert severity="info" sx={{ mt: 2 }} icon={false}>
            {explanation ? (
              <ExplanationBox text={explanation} />
            ) : (
              <Typography variant="body2" color="text.secondary">
                {selectedTable && selectedDimension
                  ? t("mt_matching.recommendationsGeneratedFull", { table: selectedTable, dimension: selectedDimension })
                  : t("mt_matching.recommendationsGenerated", { defaultValue: "Vorschläge wurden generiert." })}
              </Typography>
            )}
          </Alert>
        )}
      </CardContent>
    </Card>
  );
};

export default ScopeSelector;
