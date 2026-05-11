import React from "react";
import {
  Alert,
  Box,
  Card,
  CardContent,
  Chip,
  LinearProgress,
  Stack,
  Tooltip,
  Typography,
} from "@mui/material";
import EmojiEventsIcon from "@mui/icons-material/EmojiEvents";
import InfoOutlinedIcon from "@mui/icons-material/InfoOutlined";
import { ScopeRecommendation } from "../../../features/mtMatching/mtMatchingSlice";

interface Props {
  recommendations: ScopeRecommendation[];
  scoringMode: string;
}

const featureLabels: Record<string, string> = {
  dimension_match: "Dimension",
  system_match: "Quellsystem",
  col_name_sim: "Spaltenname",
  token_jaccard_col: "Token-Jaccard Spalte",
  token_jaccard_tbl: "Token-Jaccard Tabelle",
  werte_overlap: "Werteüberlapp",
  embedding_sim: "Semantik",
};

const rankColors: Record<number, "success" | "warning" | "error" | "default"> = {
  1: "success",
  2: "warning",
  3: "error",
};

const FeatureBar: React.FC<{ label: string; value: number }> = ({ label, value }) => (
  <Stack direction="row" alignItems="center" spacing={1} sx={{ mb: 0.5 }}>
    <Typography variant="caption" sx={{ width: 160, flexShrink: 0, color: "text.secondary" }}>
      {label}
    </Typography>
    <Box sx={{ flex: 1 }}>
      <LinearProgress
        variant="determinate"
        value={Math.round(value * 100)}
        color={value >= 0.7 ? "success" : value >= 0.4 ? "warning" : "error"}
        sx={{ height: 6, borderRadius: 3 }}
      />
    </Box>
    <Typography variant="caption" sx={{ width: 36, textAlign: "right" }}>
      {Math.round(value * 100)}%
    </Typography>
  </Stack>
);

const RecommendationResults: React.FC<Props> = ({ recommendations, scoringMode }) => {
  return (
    <Box>
      <Stack direction="row" spacing={1} alignItems="center" mb={2}>
        <Typography variant="h6">Empfehlungen</Typography>
        <Tooltip
          title={
            scoringMode === "gbt"
              ? "Scoring via trainiertes GBT-Modell (MOD_mapping_table_match)"
              : "Scoring via gewichtete Summe (GBT-Modell noch nicht trainiert)"
          }
        >
          <Chip
            size="small"
            icon={<InfoOutlinedIcon />}
            label={scoringMode === "gbt" ? "GBT-Modell" : "Regelbasiert"}
            color={scoringMode === "gbt" ? "primary" : "default"}
            variant="outlined"
          />
        </Tooltip>
      </Stack>

      <Stack spacing={2}>
        {recommendations.map((rec) => (
          <Card
            key={rec.mapping_table}
            variant="outlined"
            sx={{
              borderLeft: 4,
              borderColor:
                rec.rank === 1
                  ? "success.main"
                  : rec.rank === 2
                  ? "warning.main"
                  : "error.main",
            }}
          >
            <CardContent>
              {/* Header row */}
              <Stack direction="row" justifyContent="space-between" alignItems="flex-start" mb={1}>
                <Stack direction="row" spacing={1} alignItems="center">
                  {rec.rank === 1 && <EmojiEventsIcon color="success" fontSize="small" />}
                  <Typography variant="subtitle1" fontWeight={600}>
                    {rec.mapping_table}
                  </Typography>
                  <Chip
                    label={`Rang ${rec.rank}`}
                    size="small"
                    color={rankColors[rec.rank] ?? "default"}
                  />
                </Stack>
                <Stack alignItems="flex-end">
                  <Typography variant="h6" color="primary" fontWeight={700}>
                    {Math.round(rec.score * 100)}%
                  </Typography>
                  <Typography variant="caption" color="text.secondary">
                    {rec.dimension}
                  </Typography>
                </Stack>
              </Stack>

              {/* Feature breakdown */}
              <Box sx={{ mt: 1.5 }}>
                {Object.entries(rec.features).map(([key, val]) => (
                  <FeatureBar key={key} label={featureLabels[key] ?? key} value={val} />
                ))}
              </Box>

              {/* LLM explanation (top-1 only) */}
              {rec.explanation && (
                <Alert severity="info" sx={{ mt: 2 }} icon={false}>
                  <Typography variant="body2">{rec.explanation}</Typography>
                </Alert>
              )}
            </CardContent>
          </Card>
        ))}
      </Stack>
    </Box>
  );
};

export default RecommendationResults;
