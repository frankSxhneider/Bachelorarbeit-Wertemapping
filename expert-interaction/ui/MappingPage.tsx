import React, { useEffect } from "react";
import {
  Alert,
  Box,
  Chip,
  CircularProgress,
  Divider,
  IconButton,
  Stack,
  Tooltip,
  Typography,
} from "@mui/material";
import { useTranslation } from "react-i18next";
import SwapHorizIcon from "@mui/icons-material/SwapHoriz";
import CheckCircleIcon from "@mui/icons-material/CheckCircle";
import ErrorIcon from "@mui/icons-material/Error";
import HelpOutlineIcon from "@mui/icons-material/HelpOutline";
import RefreshIcon from "@mui/icons-material/Refresh";
import ScopeSelector from "./components/ScopeSelector";
import SuggestionsTable from "./components/SuggestionsTable";
import FeedbackHistory from "./components/FeedbackHistory";
import { useAppDispatch, useAppSelector } from "../../store/store";
import { fetchAiStatus } from "../../features/mtMatching/mtMatchingSlice";

const MappingPage: React.FC = () => {
  const { t } = useTranslation();
  const dispatch = useAppDispatch();
  const error = useAppSelector((state) => state.mapping.error);
  const { aiStatus, aiStatusLoading, aiStatusError } = useAppSelector(
    (s) => s.mtMatching
  );

  useEffect(() => {
    dispatch(fetchAiStatus());
  }, [dispatch]);

  return (
    <Box sx={{ p: 3, maxWidth: 900 }}>
      {/* Header */}
      <Stack direction="row" spacing={1} alignItems="center" mb={2}>
        <SwapHorizIcon color="primary" />
        <Typography variant="h5" fontWeight={600}>
          {t('value_mapping.title')}
        </Typography>
        <Tooltip title={t('value_mapping.tooltip')}>
          <IconButton size="small" sx={{ color: "text.secondary" }}>
            <HelpOutlineIcon fontSize="small" />
          </IconButton>
        </Tooltip>
      </Stack>

      {/* System Status */}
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
                aiStatus.mapping_model_ready
                  ? t('value_mapping.mappingModelLoaded')
                  : t('value_mapping.mappingModelNotLoaded')
              }
            >
              <Chip
                icon={
                  aiStatus.mapping_model_ready ? (
                    <CheckCircleIcon fontSize="small" />
                  ) : (
                    <HelpOutlineIcon fontSize="small" />
                  )
                }
                label={t('value_mapping.mappingModel')}
                size="small"
                color={aiStatus.mapping_model_ready ? "success" : "default"}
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

      {error && (
        <Alert severity="error" sx={{ mb: 2 }}>
          {error}
        </Alert>
      )}
      <ScopeSelector />
      <SuggestionsTable />
      <FeedbackHistory />
    </Box>
  );
};

export default MappingPage;

