// ReefWatchSim.
//
// MavlinkLite - the few MAVLink 2 messages the movement link uses (board/docs/CONTROL.md), packed
// and parsed by hand. Deliberately free of Unreal types so it also compiles on its own:
// tools/tests/mavlite_selftest.cpp checks it byte-for-byte against pymavlink.
//
// Why not c_library_v2: it is ~600 generated headers for ~9 messages, and the wire format of
// these is small and fixed (field order, offsets and CRC_EXTRA below come from pymavlink's
// common.xml, MAVLink 2: fields ordered by size, extensions after, trailing zero bytes of the
// payload truncated on send and zero-filled on receive). No signing.

#pragma once

#include <cstdint>
#include <cstring>

namespace RWMav
{
	// message ids and CRC_EXTRA (common.xml)
	enum : uint32_t
	{
		MSG_HEARTBEAT = 0,
		MSG_ATTITUDE = 30,
		MSG_LOCAL_POSITION_NED = 32,
		MSG_SERVO_OUTPUT_RAW = 36,
		MSG_COMMAND_LONG = 76,
		MSG_COMMAND_ACK = 77,
		MSG_POSITION_TARGET_LOCAL_NED = 85,
		MSG_NAMED_VALUE_INT = 252,
		MSG_STATUSTEXT = 253,
	};

	enum : uint16_t
	{
		CMD_MISSION_START = 300,
		CMD_COMPONENT_ARM_DISARM = 400,
	};

	enum : uint8_t
	{
		MAV_TYPE_GCS = 6,
		MAV_TYPE_SUBMARINE = 12,
		MAV_AUTOPILOT_INVALID = 8,
		MAV_STATE_ACTIVE = 4,
		MAV_MODE_FLAG_SAFETY_ARMED = 128,
	};

	static constexpr uint8_t STX_V2 = 0xFD;
	static constexpr int HEADER_LEN = 10;            // STX len incompat compat seq sys comp msgid(3)
	static constexpr int MAX_PAYLOAD = 255;
	static constexpr int MAX_PACKET = HEADER_LEN + MAX_PAYLOAD + 2;

	/** Full (untruncated) payload length and CRC_EXTRA of a message this link knows; false = unknown. */
	inline bool MessageInfo(uint32_t MsgId, uint8_t& OutLen, uint8_t& OutCrcExtra)
	{
		switch (MsgId)
		{
		case MSG_HEARTBEAT:                 OutLen = 9;  OutCrcExtra = 50;  return true;
		case MSG_ATTITUDE:                  OutLen = 28; OutCrcExtra = 39;  return true;
		case MSG_LOCAL_POSITION_NED:        OutLen = 28; OutCrcExtra = 185; return true;
		case MSG_SERVO_OUTPUT_RAW:          OutLen = 37; OutCrcExtra = 222; return true;
		case MSG_COMMAND_LONG:              OutLen = 33; OutCrcExtra = 152; return true;
		case MSG_COMMAND_ACK:               OutLen = 10; OutCrcExtra = 143; return true;
		case MSG_POSITION_TARGET_LOCAL_NED: OutLen = 51; OutCrcExtra = 140; return true;
		case MSG_NAMED_VALUE_INT:           OutLen = 18; OutCrcExtra = 44;  return true;
		case MSG_STATUSTEXT:                OutLen = 54; OutCrcExtra = 83;  return true;
		default: return false;
		}
	}

	/** CRC-16/MCRF4XX (MAVLink's "X.25") accumulate. */
	inline uint16_t CrcAccumulate(uint8_t B, uint16_t Crc)
	{
		uint8_t T = static_cast<uint8_t>(B ^ static_cast<uint8_t>(Crc & 0xFF));
		T = static_cast<uint8_t>(T ^ (T << 4));
		return static_cast<uint16_t>((Crc >> 8) ^ (static_cast<uint16_t>(T) << 8) ^ (static_cast<uint16_t>(T) << 3) ^ (T >> 4));
	}

	// little-endian field access (the wire is little-endian)
	inline void PutU16(uint8_t* P, uint16_t V) { P[0] = uint8_t(V); P[1] = uint8_t(V >> 8); }
	inline void PutU32(uint8_t* P, uint32_t V) { for (int i = 0; i < 4; ++i) { P[i] = uint8_t(V >> (8 * i)); } }
	inline void PutF32(uint8_t* P, float V) { uint32_t U; std::memcpy(&U, &V, 4); PutU32(P, U); }
	inline uint16_t GetU16(const uint8_t* P) { return uint16_t(P[0] | (P[1] << 8)); }
	inline uint32_t GetU32(const uint8_t* P) { return uint32_t(P[0]) | (uint32_t(P[1]) << 8) | (uint32_t(P[2]) << 16) | (uint32_t(P[3]) << 24); }
	inline int32_t GetI32(const uint8_t* P) { return static_cast<int32_t>(GetU32(P)); }
	inline float GetF32(const uint8_t* P) { const uint32_t U = GetU32(P); float V; std::memcpy(&V, &U, 4); return V; }

	/**
	 * Frame one message. Payload is the full-length payload; trailing zeros are truncated as
	 * MAVLink 2 requires (at least one byte is kept). Returns the packet length written to Out
	 * (>= MAX_PACKET bytes), or 0 for an unknown message.
	 */
	inline int Pack(uint8_t* Out, uint8_t& Seq, uint8_t SysId, uint8_t CompId, uint32_t MsgId, const uint8_t* Payload)
	{
		uint8_t FullLen = 0, CrcExtra = 0;
		if (!MessageInfo(MsgId, FullLen, CrcExtra))
		{
			return 0;
		}
		int Len = FullLen;
		while (Len > 1 && Payload[Len - 1] == 0)
		{
			--Len;
		}
		Out[0] = STX_V2;
		Out[1] = uint8_t(Len);
		Out[2] = 0;                                   // incompat flags (no signing)
		Out[3] = 0;                                   // compat flags
		Out[4] = Seq++;
		Out[5] = SysId;
		Out[6] = CompId;
		Out[7] = uint8_t(MsgId);
		Out[8] = uint8_t(MsgId >> 8);
		Out[9] = uint8_t(MsgId >> 16);
		std::memcpy(Out + HEADER_LEN, Payload, Len);
		uint16_t Crc = 0xFFFF;
		for (int i = 1; i < HEADER_LEN + Len; ++i)
		{
			Crc = CrcAccumulate(Out[i], Crc);
		}
		Crc = CrcAccumulate(CrcExtra, Crc);
		PutU16(Out + HEADER_LEN + Len, Crc);
		return HEADER_LEN + Len + 2;
	}

	/** One received message: the payload zero-filled to the message's full length. */
	struct FMessage
	{
		uint32_t MsgId = 0;
		uint8_t SysId = 0;
		uint8_t CompId = 0;
		uint8_t Payload[MAX_PAYLOAD] = {};
	};

	/**
	 * Byte-stream parser. Push every received byte; returns true when Out holds a complete
	 * message with a good CRC. Unknown message ids (no CRC_EXTRA) and bad CRCs are dropped and
	 * counted; MAVLink 1 frames and signed frames are skipped.
	 */
	class FParser
	{
	public:
		uint32_t BadCrc = 0;
		uint32_t Unknown = 0;
		uint32_t Good = 0;

		bool Push(uint8_t B, FMessage& Out)
		{
			if (N == 0)
			{
				if (B != STX_V2)
				{
					return false;
				}
				Buf[N++] = B;
				return false;
			}
			Buf[N++] = B;
			if (N < HEADER_LEN)
			{
				return false;
			}
			const int Len = Buf[1];
			const bool bSigned = (Buf[2] & 0x01) != 0;
			const int Total = HEADER_LEN + Len + 2 + (bSigned ? 13 : 0);
			if (N < Total)
			{
				return false;
			}
			N = 0;
			const uint32_t MsgId = uint32_t(Buf[7]) | (uint32_t(Buf[8]) << 8) | (uint32_t(Buf[9]) << 16);
			uint8_t FullLen = 0, CrcExtra = 0;
			if (bSigned || !MessageInfo(MsgId, FullLen, CrcExtra) || Len > FullLen)
			{
				++Unknown;
				return false;
			}
			uint16_t Crc = 0xFFFF;
			for (int i = 1; i < HEADER_LEN + Len; ++i)
			{
				Crc = CrcAccumulate(Buf[i], Crc);
			}
			Crc = CrcAccumulate(CrcExtra, Crc);
			if (Crc != GetU16(Buf + HEADER_LEN + Len))
			{
				++BadCrc;
				return false;
			}
			Out.MsgId = MsgId;
			Out.SysId = Buf[5];
			Out.CompId = Buf[6];
			std::memset(Out.Payload, 0, sizeof(Out.Payload));
			std::memcpy(Out.Payload, Buf + HEADER_LEN, Len);
			++Good;
			return true;
		}

		void Reset() { N = 0; }

	private:
		uint8_t Buf[MAX_PACKET + 13] = {};
		int N = 0;
	};

	//~ Encoders: fill a full-length payload (zeroed first) ------------------------------------

	inline void EncodeHeartbeat(uint8_t* P, uint8_t Type, uint8_t Autopilot, uint8_t BaseMode, uint32_t CustomMode, uint8_t SystemStatus)
	{
		std::memset(P, 0, 9);
		PutU32(P + 0, CustomMode);
		P[4] = Type;
		P[5] = Autopilot;
		P[6] = BaseMode;
		P[7] = SystemStatus;
		P[8] = 3;                                     // mavlink_version
	}

	/** ATTITUDE: radians, rad/s. */
	inline void EncodeAttitude(uint8_t* P, uint32_t TimeBootMs, float Roll, float Pitch, float Yaw, float RollSpeed, float PitchSpeed, float YawSpeed)
	{
		std::memset(P, 0, 28);
		PutU32(P + 0, TimeBootMs);
		PutF32(P + 4, Roll);
		PutF32(P + 8, Pitch);
		PutF32(P + 12, Yaw);
		PutF32(P + 16, RollSpeed);
		PutF32(P + 20, PitchSpeed);
		PutF32(P + 24, YawSpeed);
	}

	/** LOCAL_POSITION_NED: metres, m/s, north-east-down. */
	inline void EncodeLocalPositionNed(uint8_t* P, uint32_t TimeBootMs, float X, float Y, float Z, float Vx, float Vy, float Vz)
	{
		std::memset(P, 0, 28);
		PutU32(P + 0, TimeBootMs);
		PutF32(P + 4, X);
		PutF32(P + 8, Y);
		PutF32(P + 12, Z);
		PutF32(P + 16, Vx);
		PutF32(P + 20, Vy);
		PutF32(P + 24, Vz);
	}

	inline void EncodeCommandLong(uint8_t* P, uint8_t TargetSystem, uint8_t TargetComponent, uint16_t Command, float Param1, float Param2 = 0.f)
	{
		std::memset(P, 0, 33);
		PutF32(P + 0, Param1);
		PutF32(P + 4, Param2);
		PutU16(P + 28, Command);
		P[30] = TargetSystem;
		P[31] = TargetComponent;
		P[32] = 0;                                    // confirmation
	}

	//~ Decoders (from a zero-filled full-length payload) ----------------------------------------

	struct FHeartbeat { uint32_t CustomMode; uint8_t Type, Autopilot, BaseMode, SystemStatus; };
	inline FHeartbeat DecodeHeartbeat(const uint8_t* P) { return { GetU32(P), P[4], P[5], P[6], P[7] }; }

	struct FServoOutputRaw { uint32_t TimeUsec; uint16_t Servo[8]; };
	inline FServoOutputRaw DecodeServoOutputRaw(const uint8_t* P)
	{
		FServoOutputRaw S;
		S.TimeUsec = GetU32(P);
		for (int i = 0; i < 8; ++i)
		{
			S.Servo[i] = GetU16(P + 4 + 2 * i);
		}
		return S;
	}

	struct FPositionTargetLocalNed { uint32_t TimeBootMs; float X, Y, Z, Vx, Vy, Vz, Yaw, YawRate; uint16_t TypeMask; uint8_t Frame; };
	inline FPositionTargetLocalNed DecodePositionTargetLocalNed(const uint8_t* P)
	{
		return { GetU32(P), GetF32(P + 4), GetF32(P + 8), GetF32(P + 12), GetF32(P + 16), GetF32(P + 20), GetF32(P + 24),
			GetF32(P + 40), GetF32(P + 44), GetU16(P + 48), P[50] };
	}

	struct FNamedValueInt { uint32_t TimeBootMs; int32_t Value; char Name[11]; };
	inline FNamedValueInt DecodeNamedValueInt(const uint8_t* P)
	{
		FNamedValueInt V;
		V.TimeBootMs = GetU32(P);
		V.Value = GetI32(P + 4);
		std::memcpy(V.Name, P + 8, 10);
		V.Name[10] = 0;
		return V;
	}

	struct FStatusText { uint8_t Severity; char Text[51]; };
	inline FStatusText DecodeStatusText(const uint8_t* P)
	{
		FStatusText S;
		S.Severity = P[0];
		std::memcpy(S.Text, P + 1, 50);
		S.Text[50] = 0;
		return S;
	}

	struct FCommandAck { uint16_t Command; uint8_t Result; };
	inline FCommandAck DecodeCommandAck(const uint8_t* P) { return { GetU16(P), P[2] }; }
}
