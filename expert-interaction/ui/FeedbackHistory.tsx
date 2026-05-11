import React, { useEffect } from "react";
import {
  Table,
  TableBody,
  TableCell,
  TableContainer,
  TableHead,
  TableRow,
  Paper,
  Typography,
  Box,
  Chip,
} from "@mui/material";
import { useAppDispatch, useAppSelector } from "../../../store/store";
import { fetchFeedback } from "../../../features/mapping/mappingSlice";

const actionLabels: Record<
  string,
  { label: string; color: "success" | "error" | "info" }
> = {
  accept: { label: "Bestätigt", color: "success" },
  reject: { label: "Abgelehnt", color: "error" },
  correct: { label: "Korrigiert", color: "info" },
};

const FeedbackHistory: React.FC = () => {
  const dispatch = useAppDispatch();
  const { feedback } = useAppSelector((state) => state.mapping);

  useEffect(() => {
    dispatch(fetchFeedback());
  }, [dispatch]);

  if (feedback.length === 0) return null;

  return (
    <Box sx={{ mt: 3 }}>
      <Typography variant="h6" gutterBottom>
        Feedback-Historie ({feedback.length} Einträge)
      </Typography>
      <TableContainer component={Paper}>
        <Table size="small">
          <TableHead>
            <TableRow>
              <TableCell>Zeitpunkt</TableCell>
              <TableCell>Quellwert</TableCell>
              <TableCell>Vorschlag</TableCell>
              <TableCell>Aktion</TableCell>
              <TableCell>Korrektur</TableCell>
              <TableCell>Benutzer</TableCell>
            </TableRow>
          </TableHead>
          <TableBody>
            {[...feedback].reverse().map((fb) => {
              const info = actionLabels[fb.action] || {
                label: fb.action,
                color: "default" as const,
              };
              return (
                <TableRow key={fb.id}>
                  <TableCell>
                    {new Date(fb.timestamp).toLocaleString("de-DE")}
                  </TableCell>
                  <TableCell>{fb.source_value}</TableCell>
                  <TableCell>{fb.suggested_target}</TableCell>
                  <TableCell>
                    <Chip
                      label={info.label}
                      color={info.color}
                      size="small"
                    />
                  </TableCell>
                  <TableCell>{fb.corrected_value || "—"}</TableCell>
                  <TableCell>{fb.user_id}</TableCell>
                </TableRow>
              );
            })}
          </TableBody>
        </Table>
      </TableContainer>
    </Box>
  );
};

export default FeedbackHistory;
